"""E4: regularisation — none vs L2 (weight decay) vs dropout, 30 epochs.

The point is the train-vs-validation gap: without regularisation the network
keeps fitting the training set while validation stalls or degrades.

Run:  python experiments/e4_regularization.py [--quick] [--plot-only]
Out:  results/e4_regularization.png, results/e4_regularization_summary.json
"""
from common import (COLORS, band, mean_std, out_paths, parse_args, run_seeds, save_json,
                    setup_mpl, stack, summary_row)

EXP = "e4_regularization"
EPOCHS = 30
CONFIGS = [
    ("none", "no regularisation", {}),
    ("l2_1e-4", "L2 λ=1e-4", dict(l2=1e-4)),
    ("l2_1e-3", "L2 λ=1e-3", dict(l2=1e-3)),
    ("drop_0.2", "dropout p=0.2", dict(dropout=0.2)),
    ("drop_0.5", "dropout p=0.5", dict(dropout=0.5)),
]


def main():
    args = parse_args(__doc__)
    res = {k: run_seeds(EXP, k, args, epochs=EPOCHS, model_kw=kw) for k, _, kw in CONFIGS}

    plt = setup_mpl()
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    fig.subplots_adjust(wspace=0.3)
    for i, (k, label, _) in enumerate(CONFIGS):
        h = res[k]
        ep = h[0]["epoch"]
        for ax, key in ((axes[0], "train_acc"), (axes[1], "val_acc")):
            m, s = mean_std(h, key)
            band(ax, ep, m, s, COLORS[i], label)
        gap = stack(h, "train_acc") - stack(h, "val_acc")
        band(axes[2], ep, gap.mean(0), gap.std(0), COLORS[i], label)
    axes[0].set(title="Training accuracy (eval mode)", xlabel="epoch", ylabel="accuracy", ylim=(0.80, 1.0))
    axes[1].set(title="Validation accuracy", xlabel="epoch", ylabel="accuracy", ylim=(0.80, 0.92))
    axes[2].set(title="Generalisation gap (train − val accuracy)", xlabel="epoch", ylabel="gap")
    axes[2].axhline(0, color="#666666", linewidth=1)
    for ax in axes:
        ax.legend(fontsize=8, loc="upper left" if ax is not axes[1] else "lower right")
    fig.suptitle(f"E4  Regularisation (Adam 1e-3, mean ± std over {len(args.seeds)} seed(s))",
                 x=0.01, ha="left", y=1.04)

    png, js, root = out_paths(EXP, args)
    fig.savefig(png)
    summary = {k: summary_row(res[k]) for k, *_ in CONFIGS}
    save_json(summary, js, root)
    for k, v in summary.items():
        print(f"{k:9s} best val {v['best_val_acc_mean']:.4f}  final val {v['final_val_acc_mean']:.4f}  "
              f"final gap {v['final_gap_mean']:+.4f}")
    print("saved", png)


if __name__ == "__main__":
    main()
