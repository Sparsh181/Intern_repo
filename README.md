# Neural Network From Scratch (NumPy) — Fashion-MNIST

Intern take-home, Problem A. See `PLAN.md` for the full phase plan.

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Data

```bash
python experiments/show_samples.py   # downloads Fashion-MNIST to data/, saves results/samples.png
```

Files are fetched from the official Fashion-MNIST mirrors and verified by MD5.
Split: 50,000 train / 10,000 validation (random, seed 42) / 10,000 official test.
Pixels are flattened to 784 features and scaled to [0, 1].

## Tests

```bash
python -m pytest -q
```

## Reproducibility

All randomness goes through an explicit `np.random.Generator` created by
`nn.utils.make_rng(seed)`. The data split uses seed `42`, and model runs use seeds
`0, 1, 2`. There are no global `np.random` calls.

**Thread count matters for exact numbers.** Results are bit-for-bit identical
for the same seed *and* the same number of BLAS threads. A different thread
count changes the order float32 sums are added in. Runs then agree for the
first epochs and drift apart slightly after that (about ±0.1% accuracy). To
reproduce the reported numbers exactly, use the thread counts below:

| Step | Threads used |
|---|---|
| E1–E4 | `OMP_NUM_THREADS=3` |
| final model (`error_analysis.py`) | `OMP_NUM_THREADS=6`, which gives test 89.40%. With all 12 cores: 89.31% |

## Gradient check

```bash
python experiments/run_gradcheck.py      # -> results/gradcheck.json
```

## Experiments (Phase 8)

Each script trains every configuration for seeds 0, 1, 2 (E2: seed 0 only),
saves one JSON per run under `results/runs/<exp>/`, and writes a plot plus a
summary JSON to `results/`. Finished runs are reused, so a script can be
interrupted and restarted; `--plot-only` redraws from saved JSON and
`--quick` (1 epoch, 2k samples) checks a script end to end in under a minute.

| Script | What | Runs × epochs |
|---|---|---|
| `experiments/e1_optimizers.py` | SGD vs SGD+momentum vs Adam | 3 × 3 seeds × 20 |
| `experiments/e2_lr_sweep.py` | learning-rate sweep, Adam and SGD | 10 × 15 |
| `experiments/e3_init.py` | zeros vs Xavier vs He | 3 × 3 seeds × 15 |
| `experiments/e4_regularization.py` | none vs L2 vs dropout | 5 × 3 seeds × 30 |

One epoch (784-256-128-10, batch 128) takes ~1 s on 12 CPU cores when it has
the machine to itself. The four scripts were run in parallel with 3 BLAS
threads each and took ~25 min in total:

```bash
for e in e1_optimizers e2_lr_sweep e3_init e4_regularization; do
  OMP_NUM_THREADS=3 python experiments/$e.py > results/logs/$e.log 2>&1 &
done; wait
```

## Final model and error analysis (Phase 9)

```bash
OMP_NUM_THREADS=6 python experiments/error_analysis.py   # needs results/e4_regularization_summary.json
```

Picks the E4 configuration with the best mean **validation** accuracy,
retrains it with seed 0 (the same recipe as that E4 run), saves
`results/final_model.npz`, and evaluates the test set once. Writes
`results/error_analysis.json`, `confusion_matrix.png`, `misclassified.png`,
`confident_mistakes.png`.

## Stretch: vanishing / exploding gradients (Phase 10)

```bash
python experiments/stretch_vanishing.py  # -> results/stretch_vanishing.png/.json
```

## Results (seeds 0–2, best validation accuracy)

| | |
|---|---|
| Gradient check | max relative error 6.7e-10 (target < 1e-7); a deliberately broken backward gives 0.88 |
| E1 optimizers | SGD 0.892, SGD+momentum 0.895, Adam **0.897** |
| E2 LR sweep | Adam best at 1e-3 (0.895), SGD best at 0.3 (0.889), SGD η=1 collapses (0.22) |
| E3 init | zeros 0.101 (chance), Xavier 0.897, He 0.894 |
| E4 regularisation | none 0.900 (gap 6.2%), dropout 0.2 **0.901** (gap 4.1%), L2 1e-3 0.891 (gap 2.4%) |
| **Final model** | dropout 0.2, Adam 1e-3, 30 epochs: **test accuracy 89.40%** (val 90.03%) |
| Worst class | Shirt (recall 0.73); main confusions T-shirt↔Shirt, Pullover↔Coat |

## Report

`report/report.pdf` (4 pages + Appendix A: full gradient derivation, Appendix B: mishaps and fixes), built from `report/report.md`:

```bash
cd report && pandoc report.md -o report.pdf --pdf-engine=pdflatex --resource-path=.:.. \
  -H unicode.tex -V geometry:margin=1.3cm -V fontsize=10pt -V colorlinks
```

## Status

- [x] Phase 0 — setup, seeding helpers
- [x] Phase 1 — data loading, preprocessing, split, batching
- [x] Phase 2 — layers (Linear, ReLU, Sigmoid, Dropout, Softmax+CE, Sequential with L2)
- [x] Phase 3 — gradient derivation (report §2 summary, full derivation in Appendix A; equation refs in `nn/layers.py`)
- [x] Phase 4 — numerical gradient check
- [x] Phase 5–7 — model/init, SGD/Adam, training loop with best-val checkpoint
- [x] Phase 8 — experiments E1–E4
- [x] Phase 9 — error analysis
- [x] Phase 10 — stretch: vanishing/exploding gradients
- [x] Phase 11 — report (4 pages)
- [x] 5-minute explanation — `EXPLANATION_5MIN.md`
