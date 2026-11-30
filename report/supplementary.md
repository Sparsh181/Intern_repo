# Supplementary Material: Neural Network From Scratch

This is a companion to the 4-page `report.pdf` and is not part of it. Appendix A is the full
step-by-step gradient derivation; the main report's §2 summarises it. Appendix B
records what went wrong during the build and how each problem was fixed.

## Appendix A: full gradient derivation (Phase 3)

This appendix derives every gradient the code uses, step by step. Report §2 lists the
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
at all. That is also why zero initialisation fails (report §4, E3).

### A.5 Sigmoid (stretch experiment)

$\sigma(u)=1/(1+e^{-u})$ gives $\sigma'(u)=e^{-u}/(1+e^{-u})^2=\sigma(u)(1-\sigma(u))$.
The maximum is at $\sigma=\tfrac12$, so $\sigma'\le\tfrac14$. Each sigmoid layer
therefore scales the backward signal by at most $\tfrac14\|W\|$. Over $L$
layers that compounds to $(\tfrac14\|W\|)^L$, which is the vanishing gradient in
report §6. The code computes $\sigma(u)=\tfrac12(1+\tanh(u/2))$, the same function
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

This appendix records every mishap from the build.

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
| Wrong prediction: sigmoid + N(0,1) would vanish | Large ‖W‖ cancels σ′ ≤ 0.25 | Kept and reported in report §6 |
| Report drafts: 7 pages, a mis-attributed number, an overstated claim | The "Sandal→Sneaker 324" count came from the 1-epoch/2k-sample smoke run. "Initial loss ≈ ln 10" overstated the measured 2.45–2.61. Figures were sized too large | Corrected both claims after checking against the saved results. Resized figures to fit 4 pages |
