"""Phase 9: train the final model (chosen on validation) and analyse its test errors.

Model selection uses validation only: the E4 configuration with the best mean
validation accuracy (all E4 arms use Adam 1e-3, batch 128, 30 epochs). The test
set is evaluated exactly once, here.

Run:  python experiments/error_analysis.py [--config drop_0.2] [--quick]
Out:  results/final_model.npz, results/error_analysis.json,
      results/confusion_matrix.png, results/misclassified.png,
      results/confident_mistakes.png
"""
import argparse
import os

import numpy as np

from common import RESULTS_DIR, get_data, load_json, run_final, save_json, setup_mpl
from e4_regularization import CONFIGS as E4_CONFIGS
from nn.data import CLASS_NAMES
from nn.train import evaluate

K = len(CLASS_NAMES)


def confusion_matrix(y_true, y_pred, k=K):
    """cm[i, j] = number of samples of true class i predicted as class j."""
    cm = np.zeros((k, k), dtype=np.int64)
    np.add.at(cm, (y_true, y_pred), 1)
    return cm


def per_class_metrics(cm):
    tp = np.diag(cm).astype(float)
    recall = tp / cm.sum(1)                       # = per-class accuracy
    precision = tp / np.maximum(cm.sum(0), 1)
    f1 = 2 * precision * recall / np.maximum(precision + recall, 1e-12)
    return recall, precision, f1


def top_confusions(cm, n=6):
    off = cm.copy()
    np.fill_diagonal(off, 0)
    idx = np.argsort(off, axis=None)[::-1][:n]
    return [(int(i // K), int(i % K), int(off.flat[i])) for i in idx]


def short(name):
    return {"T-shirt/top": "T-shirt", "Ankle boot": "Boot"}.get(name, name)


def plot_cm(plt, cm, path):
    norm = cm / cm.sum(1, keepdims=True)
    fig, ax = plt.subplots(figsize=(7.2, 6.2))
    im = ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
    ax.grid(False)
    for i in range(K):
        for j in range(K):
            if cm[i, j]:
                ax.text(j, i, f"{cm[i, j]}", ha="center", va="center", fontsize=8,
                        color="white" if norm[i, j] > 0.55 else "#191919")
    names = [short(c) for c in CLASS_NAMES]
    ax.set_xticks(range(K), names, rotation=45, ha="right")
    ax.set_yticks(range(K), names)
    ax.set(xlabel="predicted class", ylabel="true class",
           title="Test confusion matrix (counts; colour = row-normalised recall)")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="fraction of true class")
    fig.savefig(path)
    plt.close(fig)


def plot_pairs(plt, X, y, pred, conf, pairs, path, per_pair=6):
    """Rows = most-confused (true -> predicted) pairs; most confident mistakes first."""
    fig, axes = plt.subplots(len(pairs), per_pair, figsize=(1.6 * per_pair, 1.95 * len(pairs)))
    for r, (t, p, n) in enumerate(pairs):
        idx = np.where((y == t) & (pred == p))[0]
        idx = idx[np.argsort(-conf[idx])][:per_pair]
        for c in range(per_pair):
            ax = axes[r, c]
            ax.axis("off")
            if c < len(idx):
                i = idx[c]
                ax.imshow(X[i].reshape(28, 28), cmap="gray_r")
                ax.set_title(f"p={conf[i]:.2f}", fontsize=8, fontweight="normal")
        axes[r, 0].text(-0.15, 0.5, f"{short(CLASS_NAMES[t])}\n→ {short(CLASS_NAMES[p])}\n({n} errors)",
                        transform=axes[r, 0].transAxes, ha="right", va="center", fontsize=9)
    fig.suptitle("Most-confused pairs (true → predicted), most confident errors first",
                 x=0.01, ha="left", fontweight="bold")
    fig.savefig(path)
    plt.close(fig)


def plot_confident(plt, X, y, pred, conf, path, n=12):
    wrong = np.where(pred != y)[0]
    idx = wrong[np.argsort(-conf[wrong])][:n]
    fig, axes = plt.subplots(2, n // 2, figsize=(1.7 * n // 2, 4.3))
    for ax, i in zip(axes.flat, idx):
        ax.imshow(X[i].reshape(28, 28), cmap="gray_r")
        ax.axis("off")
        ax.set_title(f"true {short(CLASS_NAMES[y[i]])}\npred {short(CLASS_NAMES[pred[i]])} "
                     f"{conf[i]:.2f}", fontsize=8, fontweight="normal")
    fig.suptitle("Most confidently wrong test predictions", x=0.01, ha="left", fontweight="bold")
    fig.savefig(path)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default=None, help="E4 config name; default = best on validation")
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()

    if args.config is None:
        summary = load_json("e4_regularization_summary.json",
                            os.path.join(RESULTS_DIR, "quick") if args.quick else RESULTS_DIR)
        args.config = max(summary, key=lambda k: summary[k]["best_val_acc_mean"])
        print(f"selected on validation: {args.config} "
              f"(mean best val acc {summary[args.config]['best_val_acc_mean']:.4f})")
    model_kw = {k: kw for k, _, kw in E4_CONFIGS}[args.config]

    model, hist = run_final(args.config, model_kw, quick=args.quick)
    ds = get_data(args.quick)
    test_loss, test_acc = evaluate(model, ds.X_test, ds.y_test)       # the one test evaluation

    logits = np.concatenate([model.forward(ds.X_test[i:i + 2000], train=False)
                             for i in range(0, len(ds.X_test), 2000)]).astype(np.float64)
    prob = np.exp(logits - logits.max(1, keepdims=True))
    prob /= prob.sum(1, keepdims=True)
    pred, conf = prob.argmax(1), prob.max(1)
    y = ds.y_test

    cm = confusion_matrix(y, pred)
    assert (cm.sum(1) == np.bincount(y, minlength=K)).all()
    assert np.isclose(np.trace(cm) / len(y), test_acc)
    recall, precision, f1 = per_class_metrics(cm)
    pairs = top_confusions(cm, 6)

    root = os.path.join(RESULTS_DIR, "quick") if args.quick else RESULTS_DIR
    os.makedirs(root, exist_ok=True)
    plt = setup_mpl()
    plot_cm(plt, cm, os.path.join(root, "confusion_matrix.png"))
    plot_pairs(plt, ds.X_test, y, pred, conf, pairs[:5], os.path.join(root, "misclassified.png"))
    plot_confident(plt, ds.X_test, y, pred, conf, os.path.join(root, "confident_mistakes.png"))

    wrong = pred != y
    out = dict(
        config=args.config, model_kw=model_kw, epochs=hist["config"]["epochs"],
        best_epoch=int(hist["best_epoch"]) if "best_epoch" in hist else None,
        best_val_acc=hist["best_val_acc"], test_loss=test_loss, test_acc=test_acc,
        confusion_matrix=cm.tolist(),
        per_class={CLASS_NAMES[i]: dict(recall=recall[i], precision=precision[i], f1=f1[i])
                   for i in range(K)},
        top_confusions=[dict(true=CLASS_NAMES[t], pred=CLASS_NAMES[p], count=n) for t, p, n in pairs],
        mean_conf_correct=float(conf[~wrong].mean()), mean_conf_wrong=float(conf[wrong].mean()),
        frac_wrong_with_conf_gt_0_9=float((conf[wrong] > 0.9).mean()),
    )
    save_json(out, "error_analysis.json", root)

    print(f"\nTEST  loss {test_loss:.4f}  acc {test_acc:.4f}   (val {hist['best_val_acc']:.4f})")
    print(f"{'class':12s} recall  prec    f1")
    for i in np.argsort(recall):
        print(f"{CLASS_NAMES[i]:12s} {recall[i]:.3f}  {precision[i]:.3f}  {f1[i]:.3f}")
    print("top confusions:", ", ".join(f"{CLASS_NAMES[t]}→{CLASS_NAMES[p]} {n}" for t, p, n in pairs))
    print(f"mean confidence: correct {out['mean_conf_correct']:.3f}, wrong {out['mean_conf_wrong']:.3f}")


if __name__ == "__main__":
    main()
