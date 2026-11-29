"""E2: learning-rate sweep for Adam and plain SGD.

One seed per learning rate (10 runs); the sweep is about the overall shape,
and seed-to-seed spread is measured in E1/E3/E4 (about ±0.2%).

Run:  python experiments/e2_lr_sweep.py [--quick] [--plot-only]
Out:  results/e2_lr_sweep.png, results/e2_lr_sweep_summary.json
"""
from common import (COLORS, out_paths, parse_args, run, save_json, setup_mpl, smooth,
                    summary_row)
import numpy as np

EXP = "e2_lr_sweep"
EPOCHS = 15
SWEEP = {"adam": [1e-4, 3e-4, 1e-3, 3e-3, 1e-2],
         "sgd": [0.01, 0.03, 0.1, 0.3, 1.0]}
LABEL = {"adam": "Adam", "sgd": "SGD (no momentum)"}


def main():
    args = parse_args(__doc__)
    seed = args.seeds[0]
    res = {o: {lr: run(EXP, f"{o}_lr{lr:g}", seed, args, epochs=EPOCHS, opt=o, opt_kw=dict(lr=lr))
               for lr in lrs} for o, lrs in SWEEP.items()}

    plt = setup_mpl()
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    fig.subplots_adjust(wspace=0.3)
    # left: best val acc vs learning rate
    ax = axes[0]
    for i, (o, d) in enumerate(res.items()):
        lrs = np.array(list(d))
        acc = np.array([h["best_val_acc"] for h in d.values()])
        div = np.array([h["diverged"] for h in d.values()])
        ax.plot(lrs, acc, color=COLORS[i], marker="o", markersize=6, label=LABEL[o])
        if div.any():
            ax.scatter(lrs[div], acc[div], s=90, facecolors="none", edgecolors=COLORS[7],
                       linewidths=1.5, zorder=3, label="diverged (nan)" if i == 0 or not res else None)
        b = acc.argmax()
        ax.annotate(f"{acc[b]:.3f}", (lrs[b], acc[b]), textcoords="offset points",
                    xytext=(0, 8), ha="center", fontsize=9)
    ax.set(xscale="log", title="Best validation accuracy vs learning rate",
           xlabel="learning rate η (log scale)", ylabel="best val accuracy")
    ax.legend(loc="lower left")
    # middle/right: loss curves per optimizer
    for ax, (o, d) in zip(axes[1:], res.items()):
        for j, (lr, h) in enumerate(d.items()):
            y = smooth(h["iter_loss"], 100) if h["iter_loss"] else []
            ax.plot(np.arange(len(y)) + 100, y, color=COLORS[j], label=f"η={lr:g}"
                    + (" (diverged)" if h["diverged"] else ""))
        ax.set(title=f"{LABEL[o]}: training loss (moving avg. 100)", xlabel="iteration",
               ylabel="cross-entropy", yscale="log", ylim=(0.08, 3))
        ax.legend(fontsize=8)
    fig.suptitle(f"E2  Learning-rate sweep ({EPOCHS} epochs, seed {seed})", x=0.01, ha="left", y=1.04)

    png, js, root = out_paths(EXP, args)
    fig.savefig(png)
    summary = {f"{o}_lr{lr:g}": summary_row([h]) for o, d in res.items() for lr, h in d.items()}
    save_json(summary, js, root)
    for k, v in summary.items():
        print(f"{k:14s} best val {v['best_val_acc_mean']:.4f}  diverged={v['diverged']}")
    print("saved", png)


if __name__ == "__main__":
    main()
