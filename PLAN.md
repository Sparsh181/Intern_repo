# Problem A: Neural Network From Scratch, Implementation Plan

**Goal:** a 2-hidden-layer MLP for Fashion-MNIST in pure NumPy. Prove the backprop is correct, compare SGD and Adam, run 3+ experiments and analyse the errors.

**Environment found:** Python 3.13, NumPy 2.4, matplotlib 3.10. Still needed: `pip install pytest`.

**Rule:** NumPy only for the model. matplotlib is for plots. No PyTorch, TensorFlow or sklearn models; sklearn metrics are best avoided too, so write the confusion matrix yourself.

---

## 1. Overall flow

```mermaid
flowchart TD
    P0[Phase 0<br/>Setup, repo, seeds] --> P1[Phase 1<br/>Data loading & preprocessing]
    P1 --> P2[Phase 2<br/>Layers: Linear, ReLU, Dropout,<br/>Softmax+CE]
    P2 --> P3[Phase 3<br/>Derive gradients on paper]
    P3 --> P4{Phase 4<br/>Numerical gradient check<br/>rel. error < 1e-7?}
    P4 -- no --> P2
    P4 -- yes --> P5[Phase 5<br/>Model assembly + init schemes]
    P5 --> P5T{Sanity: initial loss ≈ 2.303?<br/>Overfits 100 samples?}
    P5T -- no --> P2
    P5T -- yes --> P6[Phase 6<br/>Optimizers: SGD, Adam]
    P6 --> P7[Phase 7<br/>Training loop + logging]
    P7 --> P8[Phase 8<br/>Experiments<br/>SGD vs Adam, LR, init, L2 vs dropout, batch size]
    P8 --> P9[Phase 9<br/>Error analysis<br/>confusion matrix, misclassified images]
    P9 --> P10[Phase 10 - stretch<br/>Vanishing/exploding gradients<br/>deep sigmoid net]
    P10 --> P11[Phase 11<br/>README, report ≤4 pages,<br/>5-min explanation, chat PDF]
    P9 -.skip stretch.-> P11
```

**Key idea:** do not train anything until Phase 4 (gradient check) and the Phase 5 sanity checks pass. Almost all bugs in from-scratch nets show up there, and finding them is far cheaper before training starts.

### Suggested repo layout

```
Intern/
├── README.md               # setup + exact commands to reproduce
├── PLAN.md                 # this file
├── requirements.txt        # numpy, matplotlib, pytest
├── data/                   # Fashion-MNIST .gz files (gitignored)
├── nn/
│   ├── data.py             # download, parse IDX, normalize, split, batch iterator
│   ├── layers.py           # Linear, ReLU, Sigmoid, Dropout, SoftmaxCrossEntropy
│   ├── model.py            # MLP: stack of layers, forward/backward, params/grads, L2
│   ├── init.py             # zeros, xavier, he
│   ├── optim.py            # SGD (+momentum), Adam
│   ├── train.py            # training loop, evaluation, history logging
│   ├── gradcheck.py        # centered finite differences
│   └── utils.py            # seeding, saving results (json), plotting helpers
├── experiments/
│   ├── run_optimizers.py   # SGD vs Adam
│   ├── run_lr_sweep.py
│   ├── run_init.py
│   ├── run_regularization.py
│   ├── run_batch_size.py   # optional 4th experiment
│   ├── error_analysis.py
│   └── stretch_vanishing.py
├── tests/                  # pytest, one file per phase
├── results/                # json logs + png plots (generated)
└── report/report.md (or .pdf)
```

### Time budget (target ~7 h)

| Phase | Time |
|---|---|
| 0–1 Setup + data | 45 min |
| 2–4 Layers, derivation, grad check | 2 h |
| 5–7 Model, optimizers, training | 1 h 15 min |
| 8 Experiments | 1 h 15 min (mostly compute time) |
| 9 Error analysis | 30 min |
| 10 Stretch | 30 min (optional) |
| 11 Report + README | 1 h |

---

## Phase 0: Setup & reproducibility

**What to build**
- Repo skeleton, `requirements.txt`, `.gitignore` (`data/`, `results/*.npz`, `__pycache__`).
- `utils.set_seed(seed)`. Create one `np.random.default_rng(seed)` and pass it everywhere (init, shuffling, dropout). Never use global `np.random.*`.

**How**
- Pass `rng` explicitly into every function that uses randomness. That one habit makes every run reproducible.

**Test**
- `tests/test_utils.py`: two RNGs built from the same seed produce identical arrays.
- Done when `pytest` runs (even with 1 test) and `python -c "import nn"` works.

---

## Phase 1: Data loading & preprocessing

**What to build** (`nn/data.py`)
1. Download the four Fashion-MNIST IDX `.gz` files (train/test images and labels) from the official GitHub mirror into `data/`, skipping files that already exist.
2. Parse IDX: header via `np.frombuffer(..., dtype='>i4')`, then pixels as `uint8`.
3. Preprocess: reshape to `(N, 784)` and convert to `float32 / 255`. Optionally standardize with the **train** mean and std only, to avoid leakage.
4. Split the 60k train set into **50k train / 10k validation** with the seeded RNG. Keep the 10k test set untouched until the final numbers.
5. One-hot helper and a `batch_iterator(X, y, batch_size, rng, shuffle=True)`.

**How**
- Use validation for every choice (LR, epochs, regularization strength). Use test only once per final model.
- Class names: `T-shirt/top, Trouser, Pullover, Dress, Coat, Sandal, Shirt, Sneaker, Bag, Ankle boot`.

**Test** (`tests/test_data.py`)
- Shapes: train `(50000, 784)`, val `(10000, 784)`, test `(10000, 784)`; labels in `0..9`.
- Pixel range `[0, 1]` (or mean ≈ 0, std ≈ 1 if standardized); dtype `float32`.
- Each class has ~6000 train images (balanced dataset).
- Train/val split is disjoint and reproducible with the same seed.
- One batch per epoch covers every sample exactly once; the last partial batch is handled.
- **Visual check:** save a 5×5 grid of images with their labels to `results/samples.png` and confirm the labels match the pictures.

---

## Phase 2: Layers (forward + backward)

**What to build** (`nn/layers.py`). Every layer has `forward(x, train=True)` and `backward(dout)`, and caches whatever backward needs.

| Layer | Forward | Backward |
|---|---|---|
| `Linear(W, b)` | `out = x @ W + b` | `dW = x.T @ dout`, `db = dout.sum(0)`, `dx = dout @ W.T` |
| `ReLU` | `out = max(0, x)` | `dx = dout * (x > 0)` |
| `Sigmoid` (stretch) | `s = 1/(1+e^-x)` | `dx = dout * s * (1-s)` |
| `Dropout(p)` | train: `mask = (rng.random(x.shape) > p) / (1-p)`, `out = x*mask`; eval: identity | `dx = dout * mask` |
| `SoftmaxCrossEntropy` | `p = softmax(z)`, `L = -mean(log p[y])` | `dz = (p - Y_onehot) / N` |

**How**
- **Numerical stability:** softmax must subtract the row max first: `z - z.max(axis=1, keepdims=True)`. Compute log-softmax with the log-sum-exp trick rather than `log(softmax)`.
- Combine softmax and cross-entropy into one layer. The combined gradient is simple and stable, and it is exactly what Phase 3 derives.
- Dropout is "inverted" (scaled at train time), so evaluation needs no change.
- Store params and grads in dicts (`layer.params['W']`, `layer.grads['W']`) so optimizers can loop over them generically.

**Test** (`tests/test_layers.py`)
- Output shapes are correct for random input.
- Softmax rows sum to 1; it gives no `nan`/`inf` for logits like `[1000, 0, -1000]`.
- Cross-entropy for uniform logits equals `ln(10) ≈ 2.302585`.
- ReLU backward is zero where the input is negative.
- Dropout: in eval mode output == input; in train mode about `p` of the entries are zero and the mean is preserved (≈ input mean).
- Hand-computed tiny example: 1 sample, 2 classes, check `dz = p - y` by hand.
- (The real backward check is Phase 4.)

---

## Phase 3: Derive gradients on paper (for the report)

**What to write** (photo of handwritten pages, or LaTeX/Markdown in the report)
1. **Softmax:** $p_i = e^{z_i} / \sum_j e^{z_j}$, with Jacobian $\partial p_i / \partial z_k = p_i(\delta_{ik} - p_k)$.
2. **Cross-entropy:** $L = -\sum_i y_i \log p_i$ with one-hot $y$.
3. **Chain rule:** $\partial L/\partial z_k = -\sum_i y_i (\delta_{ik} - p_k) = p_k - y_k$. For a mini-batch mean, divide by $N$.
4. **Linear layer** $z = hW + b$: $\partial L/\partial W = h^\top \delta$, $\partial L/\partial b = \sum_n \delta_n$, $\partial L/\partial h = \delta W^\top$.
5. **ReLU** $a = \max(0, u)$: $\partial L/\partial u = \partial L/\partial a \odot \mathbb{1}[u > 0]$ (subgradient 0 at $u = 0$).
6. Full backward pass through `Linear → ReLU → Linear → ReLU → Linear → Softmax-CE`, written as the sequence of deltas.
7. **L2 term:** $\frac{\lambda}{2}\sum \|W\|^2$ adds $\lambda W$ to $dW$ (not to biases).

**Test**
- Each formula maps one-to-one to a line in `layers.py`. Write the matching equation number as a comment next to the code.
- Confirmed numerically by Phase 4.
- Be ready to re-derive it live in the follow-up interview.

---

## Phase 4: Numerical gradient check (proof of correctness)

**What to build** (`nn/gradcheck.py`)
- For each parameter entry $\theta_i$: $g^{num}_i = \dfrac{L(\theta_i+\epsilon) - L(\theta_i-\epsilon)}{2\epsilon}$, with $\epsilon = 10^{-5}$.
- Relative error: $\dfrac{\|g^{ana} - g^{num}\|_2}{\|g^{ana}\|_2 + \|g^{num}\|_2}$, reported **per parameter tensor** (W1, b1, W2, b2, W3, b3).

**How**
- Use **float64** for the check (float32 gives errors around 1e-3 that hide real bugs).
- Use a small net (e.g. 20 → 15 → 10 → 5) and a small batch (e.g. 8 samples) so the check finishes quickly. Optionally run it on the real 784-256-128-10 shape, checking only a random subset of ~200 entries per tensor.
- Turn dropout **off**, or fix the mask by reusing the same RNG seed for every forward. Otherwise the loss is not a deterministic function.
- Check with L2 on as well (λ > 0).
- Watch for ReLU kinks: if an input sits within ε of 0, one entry can disagree. Random inputs make this rare.

**Test** (`tests/test_gradcheck.py`)
- Relative error **< 1e-7** for every tensor, with and without L2. Below 1e-5 is acceptable with ReLU; above 1e-3 means a bug.
- **Mutation test:** deliberately break the backward pass (e.g. drop the `/N`, or use `W` instead of `W.T`) and assert the check now **fails**. This proves the checker itself works, which reviewers like seeing.
- Save a table of per-tensor errors to `results/gradcheck.json` for the report.

---

## Phase 5: Model assembly & initialization

**What to build**
- `nn/model.py`: `MLP(sizes=[784, 256, 128, 10], activation='relu', dropout=0.0, l2=0.0, init='he', rng=...)` with `forward`, `backward`, `loss(X, y)` (includes the L2 term), `predict`, `params()`/`grads()`.
- `nn/init.py`:
  - `zeros`: all weights 0.
  - `xavier`: $\mathcal{N}(0, 2/(n_{in}+n_{out}))$ or uniform $\pm\sqrt{6/(n_{in}+n_{out})}$.
  - `he`: $\mathcal{N}(0, 2/n_{in})$, the right choice for ReLU.
  - Biases are always 0.

**Test** (`tests/test_model.py`)
- **Initial loss ≈ ln(10) = 2.30** with He or Xavier init on random data (small random logits give near-uniform predictions).
- **Overfit test:** train on 100 samples for a few hundred steps; train accuracy should reach **~100%** and loss should approach 0. If it doesn't, something is broken in backward or the optimizer.
- Init variance check: the empirical std of He weights is ≈ `sqrt(2/n_in)`.
- Zeros init: after one backward pass, every hidden unit in a layer has an identical gradient (the symmetry problem). This is a useful fact for the report.
- Param count = 784·256+256 + 256·128+128 + 128·10+10 = **235,146**.

---

## Phase 6: Optimizers

**What to build** (`nn/optim.py`). Each class has `step(params, grads)` and works on dicts.
- **SGD:** `θ ← θ − η g` (optionally with momentum `v ← μv + g; θ ← θ − ηv`).
- **Adam:**
  ```
  m ← β1 m + (1−β1) g
  v ← β2 v + (1−β2) g²
  m̂ = m / (1−β1^t),  v̂ = v / (1−β2^t)
  θ ← θ − η m̂ / (√v̂ + ε)
  ```
  Defaults: η=1e-3, β1=0.9, β2=0.999, ε=1e-8. Remember `t` starts at 1.

**How**
- Updates must be in place (`p -= ...`) so the layer's arrays actually change, or the model must re-read updated params.

**Test** (`tests/test_optim.py`)
- **Quadratic bowl:** minimize $f(\theta)=\frac12\|\theta - c\|^2$. Both optimizers converge to `c`.
- **SGD exact step:** one step with known g and η matches the hand computation.
- **Adam first step:** thanks to bias correction, the first update has magnitude ≈ η in every coordinate (≈ η·sign(g)). Assert this.
- Params actually change in the model after `step` (catches the not-in-place bug).

---

## Phase 7: Training loop

**What to build** (`nn/train.py`)
- `train(model, optimizer, data, epochs, batch_size, rng)`:
  - Each epoch: shuffle, iterate mini-batches, forward → loss → backward → step.
  - At the end of each epoch: compute train loss/acc (on a subset is fine) and **val loss/acc** in eval mode (dropout off).
  - Return a `history` dict and save it to `results/<run_name>.json`.
  - Keep the best-by-validation weights (simple early-stopping checkpoint).
- `evaluate(model, X, y, batch_size=1000)`: batched, so memory stays small.

**How**
- Log per-iteration loss as well as per-epoch loss for the optimizer-convergence plot.
- A reasonable baseline: He init, Adam η=1e-3, batch 128, 15–20 epochs. Expect **~88–89% test accuracy**. Plain SGD η≈0.1 should be close behind with more epochs.
- One epoch of 784-256-128-10 in NumPy should take only a few seconds on this machine (12 cores).

**Test** (`tests/test_train.py`)
- Training loss after 1 epoch < initial loss.
- **Reproducibility:** two runs with the same seed give identical histories, which the README must promise.
- Val accuracy is computed with dropout off (assert the model is in eval mode).
- Smoke test: 1 epoch on 1000 samples completes in under a few seconds.

---

## Phase 8: Experiments (minimum 3; do 4 for safety)

Use the same seeds and the same epoch budget across the arms of each experiment. Ideally run **3 seeds** per configuration and plot mean ± std.

| # | Experiment | Configurations | What to plot | Expected result (sanity) |
|---|---|---|---|---|
| E1 (required) | **SGD vs Adam** | SGD η=0.1 (± momentum 0.9) vs Adam η=1e-3 | train loss vs iteration, val acc vs epoch | Adam drops faster early; tuned SGD+momentum catches up |
| E2 | **Learning-rate sweep** | Adam: 1e-4, 3e-4, 1e-3, 3e-3, 1e-2; SGD: 0.01, 0.03, 0.1, 0.3, 1.0 | final val acc vs LR (log x-axis) + loss curves | U-shape: too small = slow, too large = diverges or `nan` |
| E3 | **Initialization** | zeros vs Xavier vs He (ReLU net) | loss curves | zeros stuck near 10% acc (symmetry: all hidden units identical); He ≥ Xavier for ReLU |
| E4 | **L2 vs dropout** | none, L2 λ∈{1e-4, 1e-3}, dropout p∈{0.2, 0.5}, more epochs (~30) | train vs val acc gap | no-reg overfits (gap grows); both shrink the gap |
| E5 (opt.) | **Batch size** | 16, 64, 256, 1024 at fixed epochs | val acc vs epoch and vs wall time | small batches are noisier, with more updates per epoch |

**How**
- One script per experiment writes json to `results/` and a `.png` plot. Plotting reads the json, so you can re-plot without retraining.
- Pick final hyperparameters on **validation**, then report **test** accuracy once for the best model.

**Test**
- Each script runs end to end with a `--quick` flag (1 epoch, 2k samples) in under a minute. Run that before launching the full version.
- Results match the "expected" column. If one doesn't, investigate and explain it in the report. Surprising results are fine as long as they are explained.

---

## Phase 9: Error analysis

**What to build** (`experiments/error_analysis.py`)
- 10×10 confusion matrix (your own NumPy code via `np.add.at`), plotted as a heatmap with class names, raw and row-normalized.
- Per-class accuracy, precision and recall table.
- Top-5 most-confused pairs.
- A grid of misclassified test images for the worst pairs, each with its true label, predicted label and confidence.
- Optional: the most confidently wrong predictions.

**What to say ("why")**
- Expected confusions: **Shirt ↔ T-shirt/top, Pullover, Coat**, and **Sneaker ↔ Ankle boot / Sandal**.
- Reason: at 28×28 grayscale these classes share silhouette and texture. An MLP sees flattened pixels with **no spatial or translation structure**, so it can't use local features like collars or buttons well. Some labels are also ambiguous even to humans.
- Shirt is usually the worst class (~60–70% accuracy). Trouser and Bag are near 97–99%.

**Test**
- Row sums of the confusion matrix = true class counts (1000 each in test).
- `trace(CM) / N` == overall test accuracy from `evaluate`.

---

## Phase 10 (stretch): Vanishing / exploding gradients

**What to build** (`experiments/stretch_vanishing.py`)
- A deep network (e.g. 10 hidden layers of width 128) with **sigmoid** activations.
- Run one backward pass (or track it over training) and record the gradient norm $\|\partial L/\partial W_\ell\|$ for each layer $\ell$.
- Conditions: sigmoid + small/Xavier init (vanishing); sigmoid or linear + large init, e.g. std=1 or more (exploding); ReLU + He (healthy baseline).
- Plot: gradient norm vs layer depth (log y-axis), and loss curves per condition.

**Why it happens:** $\sigma'(x) \le 0.25$. Each layer multiplies the gradient by about $\sigma' \cdot \|W\|$, so the gradient shrinks geometrically toward the input layers. Large weights make that product greater than 1, so it explodes.

**Test**
- With sigmoid, the first-layer gradient norm is orders of magnitude smaller than the last layer's (roughly a straight declining line on a log plot).
- The ReLU+He baseline has roughly flat norms across layers.

---

## Phase 11: Deliverables

| Deliverable | Content | Check |
|---|---|---|
| **Code + README** | setup (`pip install -r requirements.txt`), how to download data, one command per experiment, the seed used, expected runtimes | Fresh clone → follow README → reproduces numbers |
| **Report (≤ 4 pages)** | 1. Approach & architecture · 2. Math derivation (Phase 3) · 3. Gradient check table · 4. SGD vs Adam + experiments with plots · 5. Error analysis · 6. Limitations (MLP has no spatial priors, limited tuning, few seeds, CPU only) | ≤ 4 pages; every plot has axes labels and a one-line takeaway |
| **5-min explanation** | Problem → how correctness was proven → key results → biggest insight → limitations | Time yourself |
| **AI conversations** | `Chat_History.pdf` in this folder, kept up to date automatically | Includes failed attempts (that's requested) |

**Final checklist**
- [ ] `pytest` all green
- [ ] Gradient check < 1e-7 on all tensors, and the mutation test fails as expected
- [ ] Overfit-100-samples passes
- [ ] ≥ 3 experiments with plots + explanation
- [ ] Confusion matrix + misclassified examples + "why"
- [ ] Test accuracy reported once, for the model selected on validation
- [ ] Same seed → same numbers
- [ ] You can explain and modify every line (the interview will test this)
