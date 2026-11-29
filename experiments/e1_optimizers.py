"""E1 (required): SGD vs SGD+momentum vs Adam.

Run:  python experiments/e1_optimizers.py [--quick] [--plot-only]
Out:  results/e1_optimizers.png, results/e1_optimizers_summary.json
"""
from common import (COLORS, band, mean_std, out_paths, parse_args, run_seeds, save_json,
                    setup_mpl, smooth, stack, summary_row)
import numpy as np

EXP = "e1_optimizers"
EPOCHS = 20
CONFIGS = [  # (name, label, optimizer, kwargs)
    ("sgd", "SGD  η=0.1", "sgd", dict(lr=0.1)),
    ("sgd_mom", "SGD + momentum 0.9  η=0.01", "sgd", dict(lr=0.01, momentum=0.9)),
    ("adam", "Adam  η=1e-3", "adam", dict(lr=1e-3)),
]


def main():
    args = parse_args(__doc__)
    results = {name: run_seeds(EXP, name, args, epochs=EPOCHS, opt=o, opt_kw=kw)
               for name, _, o, kw in CONFIGS}

    plt = setup_mpl()
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4))
    for i, (name, label, _, _) in enumerate(CONFIGS):
        h = results[name]
        k = 50
        it = np.stack([smooth(x, k) for x in stack(h, "iter_loss")])
        x = np.arange(it.shape[1]) + k
        band(a1, x, it.mean(0), it.std(0), COLORS[i], label)
        m, s = mean_std(h, "val_acc")
        band(a2, h[0]["epoch"], m, s, COLORS[i], label, marker="o", markersize=4)
    ipe = results["adam"][0]["iters_per_epoch"]
    a1.set(title="Training loss per iteration (moving avg. 50)", xlabel=f"iteration ({ipe} per epoch)",
           ylabel="cross-entropy", yscale="log")
    a2.set(title="Validation accuracy", xlabel="epoch", ylabel="accuracy", ylim=(0.80, 0.91))
    a1.legend(); a2.legend(loc="lower right")
    fig.suptitle(f"E1  Optimizers (mean ± std over {len(args.seeds)} seed(s))", x=0.01, ha="left", y=1.04)

    png, js, root = out_paths(EXP, args)
    fig.savefig(png)
    summary = {name: summary_row(results[name]) for name, *_ in CONFIGS}
    save_json(summary, js, root)
    for k, v in summary.items():
        print(f"{k:8s} best val {v['best_val_acc_mean']:.4f} ± {v['best_val_acc_std']:.4f}")
    print("saved", png)


if __name__ == "__main__":
    main()
