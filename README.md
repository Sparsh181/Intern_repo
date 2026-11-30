# Neural Network From Scratch (NumPy) — Fashion-MNIST

Intern take-home, Problem A. See `PLAN.md` for the full phase plan.

## How to run

**Requirements:** Python 3.10 or newer (tested on 3.13). It runs on CPU only,
no GPU needed. The first run needs internet access to download Fashion-MNIST
(about 30 MB). Commands below are for Linux/macOS, run from the repository root.

### 1. Get the code and install

```bash
git clone https://github.com/Sparsh181/Intern_repo.git
cd Intern_repo
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt    # numpy, matplotlib, pytest
```

### 2. Download the data and check it

```bash
python experiments/show_samples.py
```

This downloads the four Fashion-MNIST files into `data/`, checks their MD5
checksums and saves a labelled image grid to `results/samples.png`. Every
other script also downloads the data automatically if it is missing, so this
step is optional.

### 3. Run the tests (about 10 s)

```bash
python -m pytest -q                # expect: 74 passed
```

### 4. Reproduce the results

The results of every training run are committed under `results/runs/`.
Choose one of the three paths below.

**A. Redraw everything from the saved results (about 2 min, no retraining)**

```bash
python experiments/run_gradcheck.py                    # gradient check -> results/gradcheck.json
for e in e1_optimizers e2_lr_sweep e3_init e4_regularization; do
  python experiments/$e.py --plot-only                 # plots + summaries from saved runs
done
OMP_NUM_THREADS=6 python experiments/error_analysis.py # retrains final model (~1 min), test acc 89.40%
python experiments/stretch_vanishing.py                # vanishing/exploding gradients (~1 min)
```

**B. Retrain everything from scratch (about 30 min on 12 cores)**

A script **reuses** any run whose JSON already exists, so delete the saved
runs first:

```bash
rm -rf results/runs results/final_model.npz
mkdir -p results/logs
for e in e1_optimizers e2_lr_sweep e3_init e4_regularization; do
  OMP_NUM_THREADS=3 python experiments/$e.py > results/logs/$e.log 2>&1 &
done; wait                                             # the four experiments in parallel
OMP_NUM_THREADS=6 python experiments/error_analysis.py # selects the best E4 config on validation
python experiments/stretch_vanishing.py
```

The thread counts match the original runs, so the numbers come out identical
(see Reproducibility below). Without them, results may differ by about 0.1%.

**C. Smoke test: does every script run? (about 1 min each)**

```bash
for e in e1_optimizers e2_lr_sweep e3_init e4_regularization; do
  python experiments/$e.py --quick                     # 1 epoch on 2k samples, writes to results/quick/
done
python experiments/error_analysis.py --quick
python experiments/stretch_vanishing.py --quick
```

### 5. Outputs

| File | What it shows |
|---|---|
| `results/gradcheck.json` | relative error per weight/bias tensor, plus the deliberately broken run |
| `results/e1_optimizers.png` … `e4_regularization.png` | experiment plots; `*_summary.json` has the numbers |
| `results/confusion_matrix.png`, `misclassified.png`, `confident_mistakes.png` | error analysis |
| `results/error_analysis.json` | test accuracy, per-class recall/precision, top confusions |
| `results/stretch_vanishing.png` | gradient norm per layer, deep sigmoid vs ReLU |
| `report/report.pdf`, `report/supplementary.pdf` | the report; rebuild with `report/build.sh` (needs pandoc + pdflatex) |

### Code layout

| Path | Contents |
|---|---|
| `nn/data.py` | download, IDX parsing, train/val split, mini-batch iterator |
| `nn/layers.py` | Linear, ReLU, Sigmoid, Dropout, Softmax+CE, Sequential (forward/backward) |
| `nn/init.py`, `nn/model.py` | zeros/Xavier/He init; `build_mlp` |
| `nn/optim.py` | SGD (+momentum), Adam |
| `nn/train.py` | training loop, evaluation, best-validation checkpoint |
| `nn/gradcheck.py` | centred finite-difference gradient check |
| `experiments/` | one script per experiment; shared helpers in `common.py` |
| `tests/` | pytest suite, one file per phase |

## Data details

Files are fetched from the official Fashion-MNIST mirrors and verified by MD5.
Split: 50,000 train / 10,000 validation (random, seed 42) / 10,000 official test.
Pixels are flattened to 784 features and scaled to [0, 1].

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

## Training budget (epochs)

One epoch is one pass over the 50,000 training images: 391 mini-batches of 128.

| Run | Epochs per run | Runs | Epochs where the best val acc was reached |
|---|---|---|---|
| E1 optimizers | 20 | 3 configs × 3 seeds | 14–20 |
| E2 learning-rate sweep | 15 | 10 learning rates × 1 seed | 9–15 |
| E3 initialisation | 15 | 3 inits × 3 seeds | 12–14 (zeros: 1, never learns) |
| E4 regularisation | 30 | 5 configs × 3 seeds | 18–30 |
| **Final model** (dropout 0.2, Adam 1e-3) | **30** | 1 | **30** |
| Stretch (10-layer nets, SGD) | 5 | 4 | the exploding ReLU net diverged in epoch 1 |
| `--quick` smoke tests | 1 (on 2k samples) | | |

In total about 960 full epochs. The final model's best validation accuracy
came at its last epoch (30), so a few more epochs might add a little; most
E4 runs peaked between epochs 22 and 30.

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

- `report/report.pdf`: the report, 4 pages (approach, derivation, gradient
  check, experiments, error analysis, stretch, limitations).
- `report/supplementary.pdf`: a separate companion, not part of the 4 pages.
  Appendix A has the full step-by-step gradient derivation. Appendix B lists
  what went wrong during the build and how each problem was fixed.

Both are built from their `.md` sources with `report/build.sh` (needs pandoc and pdflatex).

## Status

- [x] Phase 0 — setup, seeding helpers
- [x] Phase 1 — data loading, preprocessing, split, batching
- [x] Phase 2 — layers (Linear, ReLU, Sigmoid, Dropout, Softmax+CE, Sequential with L2)
- [x] Phase 3 — gradient derivation, step by step in report §2 (softmax Jacobian, softmax+CE → p−y, linear, ReLU, full backward pass, L2); extras (sigmoid, dropout, gradient-check error) in `report/supplementary.pdf`
- [x] Phase 4 — numerical gradient check
- [x] Phase 5–7 — model/init, SGD/Adam, training loop with best-val checkpoint
- [x] Phase 8 — experiments E1–E4
- [x] Phase 9 — error analysis
- [x] Phase 10 — stretch: vanishing/exploding gradients
- [x] Phase 11 — report (4 pages)
- [x] 5-minute explanation — `EXPLANATION_5MIN.md`
