# Neural Network From Scratch: Fashion-MNIST in NumPy

## 1. Approach

A 784-256-128-10 MLP (235,146 parameters) with ReLU hidden layers and a
combined softmax + cross-entropy output, written in NumPy only
(`nn/`). Every layer has `forward`/`backward` and caches what backward needs.
Parameters and gradients are dicts, so the optimisers (SGD with optional
momentum, Adam) loop over them generically and update in place. All randomness
(init, shuffling, dropout masks) flows from explicit `np.random.Generator`
objects: same seed + thread count = identical run (App. B).

Data: the official 60k training set is split at random (seed 42) into **50k
train / 10k validation**. The 10k test set is touched once, for the final
model. Pixels are scaled to [0, 1]. Every choice (learning rate, epochs,
regularisation) is made on validation, and training keeps the weights from the
epoch with the best validation accuracy.

Order of work: layers, then the gradient proof (§3), then sanity checks (initial loss close to ln 10 = 2.30: 2.45 with
Xavier and 2.61 with He, because the logits have std ≈ 1; overfit 100 samples to
100%), and only then train. There are 74 pytest tests, one file per phase.

## 2. Gradient derivation

Notation: one sample with logits $z\in\mathbb{R}^{K}$ and one-hot label $y$.
For a mini-batch of $N$ samples the loss is averaged, which divides every
gradient by $N$.

**(Eq.1) Softmax.** $p_i = e^{z_i}/\sum_j e^{z_j}$, whose Jacobian is
$\partial p_i/\partial z_k = p_i(\delta_{ik} - p_k)$.

**(Eq.2) Cross-entropy.** $L = -\sum_i y_i \log p_i$.

**(Eq.3) Softmax + CE together.**
$$\frac{\partial L}{\partial z_k} = -\sum_i \frac{y_i}{p_i}\,p_i(\delta_{ik}-p_k)
= -y_k + p_k\sum_i y_i = p_k - y_k ,$$
using $\sum_i y_i = 1$. For the batch mean this becomes $\delta^{(3)} = (P - Y)/N$.
Fusing the two layers avoids forming the Jacobian and dividing by a small
$p_i$. The forward pass computes $\log p$ with the log-sum-exp trick
(subtract the row max), so logits like $[1000, 0, -1000]$ give no `nan`.

**(Eq.4) Linear layer** $z = hW + b$, where $h$ is $N\times n_{in}$:
$\partial L/\partial W = h^\top\delta$, $\partial L/\partial b = \sum_n \delta_n$, and
$\partial L/\partial h = \delta W^\top$.

**(Eq.5) ReLU** $a=\max(0,u)$: $\partial L/\partial u = \partial L/\partial a \odot \mathbf{1}[u>0]$,
taking the subgradient 0 at $u=0$.

**(Eq.6) Full backward pass** for $h_1=\text{ReLU}(XW_1+b_1)$,
$h_2=\text{ReLU}(h_1W_2+b_2)$ and $z=h_2W_3+b_3$:
$$\delta_3=\tfrac{1}{N}(P-Y),\quad \nabla W_3=h_2^\top\delta_3;\qquad
\delta_2=(\delta_3W_3^\top)\odot\mathbf{1}[h_2>0],\quad \nabla W_2=h_1^\top\delta_2;$$
$$\delta_1=(\delta_2W_2^\top)\odot\mathbf{1}[h_1>0],\quad \nabla W_1=X^\top\delta_1;\qquad
\nabla b_\ell=\textstyle\sum_n\delta_{\ell,n}.$$

**(Eq.7) L2 penalty.** Adding $\frac{\lambda}{2}\sum_\ell\|W_\ell\|_F^2$ to the
loss adds $\lambda W_\ell$ to $\nabla W_\ell$. Biases are not penalised.

Each equation number appears as a comment on the line of `nn/layers.py`
that implements it. Appendix A gives the full step-by-step derivation.

## 3. Proof of correctness: numerical gradient check

For every parameter entry, the centred difference
$g^{num}_i=[L(\theta_i+\epsilon)-L(\theta_i-\epsilon)]/2\epsilon$ with
$\epsilon=10^{-5}$ is compared with backprop through the relative error
$\|g^{ana}-g^{num}\|/(\|g^{ana}\|+\|g^{num}\|)$, per tensor. The check uses
float64 and dropout off, so the loss is deterministic
(`python experiments/run_gradcheck.py`). "Small" is 784-32-16-10 and "full" is
784-256-128-10.

| Net (batch 16) | W1 | b1 | W2 | b2 | W3 | b3 |
|---|---|---|---|---|---|---|
| small, all entries | 1.6e-10 | 6.7e-11 | 1.0e-10 | 4.0e-11 | 1.1e-10 | 4.7e-11 |
| small, all, L2 1e-3 | 3.0e-10 | 1.1e-10 | 1.8e-10 | 7.5e-11 | 1.5e-10 | 8.6e-11 |
| full, 200/tensor, L2 | 6.7e-10 | 3.7e-10 | 6.2e-10 | 2.5e-10 | 1.5e-10 | 9.7e-11 |
| mutation: no `/N` | 0.88 | 0.88 | 0.88 | 0.88 | 0.88 | 0.88 |

All errors are below 1e-9, well under the 1e-7 target. The mutation row shows
the checker is not trivially passing: removing a single `/N` (batch size 16)
gives an error of 0.88, close to the predicted
$(16-1)/(16+1) = 0.88$.

## 4. Experiments

Common setup: He init, batch 128, Adam η=1e-3 unless stated. The numbers are
the **best validation accuracy**, as mean ± std over seeds 0–2 (E2 uses seed 0
only). The seed-to-seed std is 0.1–0.3%, so differences smaller than about
0.3% are noise.

### E1: SGD vs Adam (20 epochs)

![E1: training loss per iteration and validation accuracy, mean ± std over 3 seeds.](../results/e1_optimizers.png){width=70%}

| Optimizer | best val acc | final val acc | train−val gap |
|---|---|---|---|
| SGD η=0.1 | 0.892 ± 0.003 | 0.882 | 3.0% |
| SGD + momentum 0.9, η=0.01 | 0.895 ± 0.001 | 0.891 | 3.4% |
| Adam η=1e-3 | **0.897 ± 0.002** | 0.896 | 5.1% |

Adam reaches 88% validation accuracy by epoch 5 (SGD: about epoch 10) and a
lower training loss (0.17 vs 0.22), but the final difference is only 0.5%.
SGD at η=0.1 and momentum SGD at η=0.01 have almost identical loss curves,
because momentum μ scales the effective step to η/(1−μ) = 0.1. Momentum's gain
is a smoother path (less noisy validation, lower std). Adam fits faster and so
overfits more (5.1% gap), which leads into E4.

### E2: Learning-rate sweep (15 epochs)

![E2: best validation accuracy vs learning rate, and loss curves per learning rate.](../results/e2_lr_sweep.png){width=82%}

Both optimisers show the expected inverted U. Adam is flat across a wide range
(88.4–89.5% from 1e-4 to 1e-2, best at **1e-3**). SGD is much more sensitive.
It is slow at 0.01 (85.8%) and best at 0.3 (88.9%). At η=1 it never produces
`nan`, but the loss jumps around 2 and accuracy collapses to 22%: the steps
overshoot, yet the softmax-CE loss stays bounded. Adam's insensitivity comes
from dividing each step by $\sqrt{\hat v}$, so the step size is about η
whatever the gradient's scale.

### E3: Initialisation (15 epochs; curves in `results/e3_init.png`)

| Init | initial val loss | best val acc |
|---|---|---|
| zeros | 2.303 | 0.101 ± 0.002 (chance) |
| Xavier | 2.445 | 0.897 ± 0.002 |
| He | 2.588 | 0.894 ± 0.001 |

Zeros init never learns, for a reason that is stronger than symmetry. With
$W=0$ every hidden activation is $\text{ReLU}(0)=0$, so
$\nabla W_3 = h_2^\top\delta = 0$ and the back-propagated signal
$\delta W_3^\top = 0$. Only $b_3$ receives a gradient, and it can only learn
the class prior, which is uniform, so the loss stays at exactly
$\ln 10$. Xavier and He are indistinguishable here (the difference is within
1.5 std). With only two hidden layers the 2× variance difference cannot
compound, so He's advantage needs depth (see §6).

### E4: Regularisation (30 epochs)

![E4: training and validation accuracy and the generalisation gap.](../results/e4_regularization.png){width=82%}

| Config | best val acc | final train−val gap |
|---|---|---|
| none | 0.8996 ± 0.0008 | 6.2% |
| L2 λ=1e-4 | 0.8982 ± 0.0011 | 5.0% |
| L2 λ=1e-3 | 0.8906 ± 0.0001 | 2.4% |
| dropout 0.2 | **0.9005 ± 0.0007** | 4.1% |
| dropout 0.5 | 0.8899 ± 0.0017 | 2.3% |

Without regularisation the gap grows steadily to 6.2% while validation
accuracy levels off. Both regularisers shrink the gap in proportion to their
strength. The strong settings (L2 1e-3, dropout 0.5) roughly halve it but
underfit, losing about 1% of validation accuracy. Dropout 0.2 is best, but only
0.1% ahead of no regularisation, which is within noise. A smaller gap does not
by itself mean better accuracy: in 30 epochs, overfitting has widened the gap
without yet lowering validation accuracy.

## 5. Final model and error analysis

Selected on validation: **dropout 0.2**, Adam 1e-3, 30 epochs, with the best
epoch's weights (seed 0, best epoch 30). **Test accuracy is 89.40%** (loss
0.321; validation 90.03%). The test set was evaluated once, for this model
only (`python experiments/error_analysis.py`).

\begin{figure}[t]\centering
\includegraphics[width=0.44\textwidth]{../results/confusion_matrix.png}\hfill
\includegraphics[width=0.54\textwidth]{../results/misclassified.png}
\caption{Left: test confusion matrix. Right: the five most-confused pairs, most confident errors first.}
\end{figure}

| Class | Shirt | Pullover | Coat | T-shirt | Dress | Boot | Sneaker | Sandal | Trouser | Bag |
|---|---|---|---|---|---|---|---|---|---|---|
| recall | **0.73** | 0.80 | 0.83 | 0.85 | 0.89 | 0.96 | 0.96 | 0.97 | 0.97 | 0.98 |
| precision | 0.71 | 0.82 | 0.79 | 0.86 | 0.91 | 0.97 | 0.95 | 0.97 | 1.00 | 0.97 |

Most confused pairs: T-shirt→Shirt (107), Shirt→T-shirt (104),
Pullover→Coat (96), Pullover→Shirt (80), Coat→Pullover (77) and Coat→Shirt (73).
Almost all errors fall inside one group: **upper-body garments** (T-shirt,
Pullover, Coat, Shirt). Footwear errors are rare after training, though they
dominate in a barely trained model (1 epoch on 2k samples: Sandal→Sneaker 324).

**Why.**

- **Shared silhouette.** At 28×28 in grayscale, a long-sleeved shirt, a
  pullover and a coat have nearly the same outline. What tells them apart is a
  collar, buttons, a zip or the texture, all small local features.
- **No spatial prior in an MLP.** The network sees 784 independent inputs. It
  has no convolution, weight sharing or translation invariance, so it has to
  learn "buttons down the middle" separately for every pixel position. That is
  exactly the kind of feature it is worst at.
- **Shirt is defined by exclusion.** It overlaps with all three neighbours,
  which is why it has both the lowest recall and the lowest precision.
- **Label noise and ambiguity.** The most confidently wrong predictions (17%
  of errors have confidence > 0.9; `results/confident_mistakes.png`) include a
  "Boot" image showing a pair of shoes, a "T-shirt" that is a crop top and a
  "Trouser" that looks like a jumpsuit. Some of these labels are debatable even
  for a human.
- **Calibration.** Mean confidence is 0.94 on correct predictions and 0.68 on
  wrong ones, so confidence is informative but not reliable.

## 6. Stretch: vanishing and exploding gradients

![Stretch: per-layer gradient norms at init (log scale) and SGD training.](../results/stretch_vanishing.png){width=82%}

A deeper network, 784 → 10×128 → 10, with gradient norms measured at
initialisation (3 seeds) and then 5 epochs of plain SGD with η=0.05. Adam would
rescale each step and hide the effect.

| Condition | ‖∇W₁‖ / ‖∇W₁₁‖ | val acc after 5 ep |
|---|---|---|
| sigmoid + Xavier | **2e-6** (vanishing) | 0.11 (chance) |
| sigmoid + N(0,1) | 0.17 | 0.71 |
| ReLU + N(0, (2·He)²) | ≈0.5, norms ≈1e4 (exploding) | diverged in epoch 1 |
| ReLU + He | 2.0 | **0.87** |

With sigmoid and Xavier init, each layer multiplies the backward signal by
about $\sigma'(u)\,\|W\|$. Since $\sigma' \le 0.25$ and Xavier keeps
$\|W\| \approx 1$, the signal shrinks by about 4× per layer, a straight line
on the log plot. The first layer's gradient is 10⁶× smaller than the last's,
and the network stays at chance. Doubling He's std makes the
per-layer gain about 2, so activations and gradients grow by about 2¹⁰ and the
first SGD steps overflow. He init (gain ≈ 1 for ReLU) keeps the norms flat and
trains normally.

**A prediction that failed.** I expected sigmoid + N(0,1) to vanish even
faster, through saturation. It does not: the large $\|W\|$ roughly cancels the
small $\sigma'$. It still trains slowly (71% vs 87%) because many units are
saturated.

## 7. Limitations

- An MLP has no spatial prior. Small CNNs typically reach 91–93% on this dataset, and
  the Shirt/Coat/Pullover errors are exactly what convolutions address.
- Tuning covered one axis at a time with fixed epoch budgets: no joint search,
  learning-rate schedule or data augmentation.
- Only 3 seeds (1 for E2). Dropout 0.2 vs none and Xavier vs He are within
  noise, and are reported that way.
- Training metrics use a fixed 10k-sample subset of the training set, in eval mode.

\newpage

## Appendix A: full gradient derivation (Phase 3)

This appendix derives every gradient the code uses, step by step. §2 lists the
results, and each equation number matches a comment in `nn/layers.py`.

**Shapes** for a mini-batch of $N$ images:

| Symbol | Meaning | Shape |
|---|---|---|
| $X$ | input batch | $N\times784$ |
| $W_1, b_1$ / $W_2, b_2$ / $W_3, b_3$ | weights, biases | $784\times256$, $256$ / $256\times128$, $128$ / $128\times10$, $10$ |
| $u_1=XW_1+b_1,\ h_1=\text{ReLU}(u_1)$ | layer 1 pre-/post-activation | $N\times256$ |
| $u_2=h_1W_2+b_2,\ h_2=\text{ReLU}(u_2)$ | layer 2 | $N\times128$ |
| $Z=h_2W_3+b_3,\ P=\text{softmax}(Z)$ | logits, probabilities | $N\times10$ |
| $Y$ | one-hot labels | $N\times10$ |

Loss: $\mathcal{L} = \frac1N\sum_{n=1}^N L_n + \frac{\lambda}{2}\sum_\ell\|W_\ell\|_F^2$,
with $L_n = -\sum_k Y_{nk}\log P_{nk}$. Throughout, $\delta$ denotes
$\partial\mathcal{L}/\partial(\text{pre-activation})$, a matrix the same shape as
that pre-activation.

### A.1 Softmax Jacobian (Eq.1)

For one sample, $p_i = e^{z_i}/S$ with $S=\sum_j e^{z_j}$, so $\partial S/\partial z_k = e^{z_k}$.
By the quotient rule:
$$\frac{\partial p_i}{\partial z_k}=\frac{\delta_{ik}e^{z_i}S - e^{z_i}e^{z_k}}{S^2}
= p_i\delta_{ik} - p_ip_k = p_i(\delta_{ik}-p_k).$$
The case $i=k$ gives $p_i(1-p_i)$, and $i\neq k$ gives $-p_ip_k$.

**Shift invariance.** $\text{softmax}(z-c)=\text{softmax}(z)$ for any constant
$c$, because $e^{-c}$ cancels between numerator and denominator. The code uses
$c=\max_j z_j$, so every exponent is $\le 0$ and nothing overflows. The log of
the softmax is computed as $\log p_i = (z_i-c) - \log\sum_j e^{z_j-c}$
(log-sum-exp), which never takes $\log 0$.

### A.2 Cross-entropy through the softmax (Eq.2, Eq.3)

$L=-\sum_i y_i\log p_i$ gives $\partial L/\partial p_i = -y_i/p_i$. By the chain
rule over every $p_i$ that depends on $z_k$:
$$\frac{\partial L}{\partial z_k}=\sum_i\frac{\partial L}{\partial p_i}\frac{\partial p_i}{\partial z_k}
=\sum_i\Big(-\frac{y_i}{p_i}\Big)p_i(\delta_{ik}-p_k)=-y_k+p_k\sum_i y_i=p_k-y_k,$$
using $\sum_i y_i=1$ for a one-hot label. The $1/p_i$ cancels exactly, which is
why fusing the two layers is numerically stable. Averaging over the batch
divides each sample's gradient by $N$:
$$\boxed{\ \delta_3=\frac{\partial\mathcal{L}}{\partial Z}=\frac1N(P-Y)\ }\qquad(N\times10)$$

**Sanity value.** With all logits equal, $p_k=1/10$ and $L=\ln 10\approx2.303$,
which a test checks.

### A.3 Linear layer (Eq.4)

Write $z_{nj}=\sum_i h_{ni}W_{ij}+b_j$ and let $\delta_{nj}=\partial\mathcal{L}/\partial z_{nj}$.
Since $\partial z_{nj}/\partial W_{ij}=h_{ni}$, $\partial z_{nj}/\partial b_j=1$
and $\partial z_{nj}/\partial h_{ni}=W_{ij}$:
$$\frac{\partial\mathcal{L}}{\partial W_{ij}}=\sum_n h_{ni}\delta_{nj}\Rightarrow\nabla W=h^\top\delta,\qquad
\frac{\partial\mathcal{L}}{\partial b_j}=\sum_n\delta_{nj}\Rightarrow\nabla b=\textstyle\sum_n\delta_n,\qquad
\frac{\partial\mathcal{L}}{\partial h_{ni}}=\sum_j\delta_{nj}W_{ij}\Rightarrow\nabla h=\delta W^\top.$$
Shapes check: $h^\top\delta$ is $(n_{in}\times N)(N\times n_{out})=n_{in}\times n_{out}$,
the same shape as $W$. The sum over $n$ inside $h^\top\delta$ adds up the
contributions from the whole batch; the $1/N$ is already in $\delta$.

### A.4 ReLU (Eq.5)

$a=\max(0,u)$ elementwise, so $\partial a/\partial u=\mathbf{1}[u>0]$, with the
subgradient 0 at $u=0$. Because each output depends only on its own input, the
Jacobian is diagonal and the backward pass is elementwise:
$\nabla u=\nabla a\odot\mathbf{1}[u>0]$. Units with $u\le 0$ pass no gradient
at all. That is also why zero initialisation fails (§4, E3).

### A.5 Sigmoid (stretch experiment)

$\sigma(u)=1/(1+e^{-u})$ gives $\sigma'(u)=e^{-u}/(1+e^{-u})^2=\sigma(u)(1-\sigma(u))$.
The maximum is at $\sigma=\tfrac12$, so $\sigma'\le\tfrac14$. Each sigmoid layer
therefore scales the backward signal by at most $\tfrac14\|W\|$. Over $L$
layers that compounds to $(\tfrac14\|W\|)^L$, which is the vanishing gradient in
§6. The code computes $\sigma(u)=\tfrac12(1+\tanh(u/2))$, the same function
without overflow for large $|u|$.

### A.6 Inverted dropout

In training, $a=x\odot m$ with $m_i=\mathbf{1}[\text{keep}_i]/(1-p)$, where each
unit is kept with probability $1-p$. Then
$E[a_i]=(1-p)\cdot x_i/(1-p)=x_i$, so evaluation can use $a=x$ unchanged. The
mask is a constant in the backward pass, so $\nabla x=\nabla a\odot m$.

### A.7 L2 penalty (Eq.7)

$\frac{\partial}{\partial W}\frac{\lambda}{2}\|W\|_F^2=\lambda W$, so the full
gradient is $\nabla W_\ell = h_{\ell-1}^\top\delta_\ell+\lambda W_\ell$.
Biases are not penalised. For plain SGD, one step is
$W\leftarrow(1-\eta\lambda)W-\eta\,h^\top\delta$, which is why L2 is also called
weight decay.

### A.8 Full backward pass (Eq.6)

Chaining A.2 → A.3 → A.4 from the output back to the input, with
$h_0=X$:
$$\begin{aligned}
\delta_3&=\tfrac1N(P-Y), & \nabla W_3&=h_2^\top\delta_3+\lambda W_3, & \nabla b_3&=\textstyle\sum_n\delta_{3,n},\\
\delta_2&=(\delta_3W_3^\top)\odot\mathbf{1}[u_2>0], & \nabla W_2&=h_1^\top\delta_2+\lambda W_2, & \nabla b_2&=\textstyle\sum_n\delta_{2,n},\\
\delta_1&=(\delta_2W_2^\top)\odot\mathbf{1}[u_1>0], & \nabla W_1&=X^\top\delta_1+\lambda W_1, & \nabla b_1&=\textstyle\sum_n\delta_{1,n}.
\end{aligned}$$
With dropout, multiply by the same mask $m_\ell$ right after each
$\mathbf{1}[u_\ell>0]$. The cost is about twice the forward pass: two matrix
products per layer instead of one.

### A.9 Why the gradient check works

A Taylor expansion gives
$L(\theta\pm\epsilon)=L\pm\epsilon L'+\tfrac{\epsilon^2}{2}L''\pm\tfrac{\epsilon^3}{6}L'''+\dots$
Subtracting the two cancels the even terms:
$$\frac{L(\theta+\epsilon)-L(\theta-\epsilon)}{2\epsilon}=L'+\tfrac{\epsilon^2}{6}L'''+O(\epsilon^4).$$
So the truncation error is $O(\epsilon^2)\approx10^{-10}$, where a one-sided
difference would give $O(\epsilon)$. Round-off adds about $u|L|/\epsilon$, where
$u$ is the machine precision: $10^{-16}/10^{-5}=10^{-11}$ in float64, but
$10^{-7}/10^{-5}=10^{-2}$ in float32. That is why the check runs in float64.

**Predicting the mutation result.** If the $1/N$ is dropped, the analytic
gradient becomes $g^{ana}=Ng$ while $g^{num}=g$, so
$$\frac{\|Ng-g\|}{\|Ng\|+\|g\|}=\frac{N-1}{N+1}=\frac{15}{17}=0.882\quad(N=16),$$
which matches the measured 0.88 for every tensor.


\newpage

## Appendix B: what went wrong and how it was fixed

This appendix records every mishap from the build. Both appendices are outside
the 4-page main report.

| Mishap | Cause | Fix |
|---|---|---|
| Test "initial loss = ln 10 ± 0.25" failed (He 2.65–3.01) | The expectation was wrong, not the code: He/Xavier give logits with std ≈ 1, so $E[L] \approx \ln 10 + \text{Var}/2$. On uniform noise He gave 3.01 because noise has more energy than real images | Measured real values first (Xavier 2.45, He 2.61). Split into an exact test (shrink $W_3$ so logits ≈ 0, giving ln 10 to 1e-3) and a range test on real images |
| Divergence test: Adam at η=1e6 did **not** diverge (val acc 0.78) | Adam's step is about η·sign(g) whatever the gradient's size, so the loss stayed finite | Used SGD at η=1e3, which overflows to `nan` in epoch 1. The test now asserts `diverged` and that the epoch-0 weights were kept |
| SGD at η=1 (E2) not flagged as diverged | The detector only catches `nan`/`inf`. The loss bounced around 2 without overflowing | Reported as "collapsed to 22%" rather than diverged. A known blind spot of the detector |
| Experiment run crashed on restart: empty result JSON files | A write that failed partway left empty files, and the resume logic trusted any file that existed (root cause not pinned down) | `save_json` now serialises fully, writes to a temp file and renames atomically |
| `--quick` plots crashed | 16 iterations is less than the 50-step smoothing window, giving an empty array | The window shrinks to at most a quarter of the run |
| Session cut off mid-experiment | Connection lost | Runs are saved one file each and skipped if already done, so scripts resume where they stopped |
| Runtime estimate off by about 4× (planned 1¾ h, took 25 min) | Timed one epoch (6.7 s) while the CPU was shared; alone it is about 1 s | Run time is now quoted from measured wall time (README) |
| Final result first did not reproduce from a fresh GitHub clone (89.31% vs 89.40%) | BLAS thread count (12 vs 6) changes the float32 summation order. Runs match for 2 epochs, then drift | Confirmed: with 6 threads the clone gives exactly 89.40%. README now records the thread counts, and the "same seed, same numbers" claim is qualified |
| Wrong prediction: sigmoid + N(0,1) would vanish | Large ‖W‖ cancels σ′ ≤ 0.25 | Kept and reported in §6 |
| Report drafts: 7 pages, a mis-attributed number, an overstated claim | The "Sandal→Sneaker 324" count came from the 1-epoch/2k-sample smoke run. "Initial loss ≈ ln 10" overstated the measured 2.45–2.61. Figures were sized too large | Corrected both claims after checking against the saved results. Resized figures to fit 4 pages |
