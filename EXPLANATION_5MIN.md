# 5-Minute Explanation: Neural Network From Scratch

A script to speak from, at about 140 words a minute. Times are cumulative.
Show the figure named in each section while you talk. Every number here comes
from `results/`.

---

## 1. The problem (0:00 – 0:40)

> "I built a neural network for Fashion-MNIST using only NumPy: no PyTorch, no
> autograd. It's a two-hidden-layer MLP, 784 → 256 → 128 → 10, about 235
> thousand parameters, with ReLU and a softmax cross-entropy output.
>
> The task had three parts: show the backprop is correct, compare SGD and
> Adam, and analyse the errors. I split the 60k training images into 50k train
> and 10k validation, made every choice on validation, and evaluated the test
> set exactly once at the end."

## 2. How I proved it's correct (0:40 – 1:40)

**Show:** the gradient-check table (report §3).

> "Before training anything, I proved the gradients right. For softmax plus
> cross-entropy, the derivative simplifies to p minus y over N, and the rest
> is the chain rule through the linear and ReLU layers.
>
> Then I checked every gradient numerically with centred finite differences in
> float64. The worst relative error across all six weight and bias tensors is
> about 7 × 10⁻¹⁰, against a target of 10⁻⁷.
>
> A check that always passes proves nothing, so I also broke the code on
> purpose. Removing the divide-by-N gives an error of 0.88, which is exactly the
> (N−1)/(N+1) you'd predict for a batch of 16. So the checker can tell right
> from wrong. Two more sanity gates: the network overfits 100 samples to 100%,
> and the same seed gives identical runs (with the same number of CPU
> threads; a different thread count changes the float32 rounding slightly)."

## 3. Key results (1:40 – 3:20)

**Show:** E1 plot, then E4 plot.

> "**SGD vs Adam.** Adam learns faster. It reaches 88% validation accuracy in
> about 5 epochs, where SGD needs about 10, but after 20 epochs they end within
> half a percent: 89.7 vs 89.2. A nice detail: SGD at 0.1 and momentum SGD at
> 0.01 have nearly identical curves, because momentum 0.9 multiplies the
> effective step by 10. What momentum really buys is a smoother path.
>
> **Learning rate.** Adam is forgiving. Anything from 10⁻⁴ to 10⁻² works, because
> it normalises each step. Plain SGD is sensitive and collapses at η = 1.
>
> **Initialisation.** Zero init stays at chance forever, for a stronger reason
> than symmetry. With ReLU every hidden activation is zero, so no gradient
> reaches the hidden layers at all. Only the output bias learns.
>
> **Regularisation.** With no regularisation the train–validation gap grows to
> 6%. L2 and dropout shrink it in proportion to their strength, but the strong
> settings underfit and lose a point of accuracy. A smaller gap didn't mean
> better accuracy.
>
> **Final model:** dropout 0.2, picked on validation, gets **89.4% on the test
> set**."

## 4. Error analysis, the most interesting part (3:20 – 4:15)

**Show:** confusion matrix and misclassified grid.

> "Almost all the errors are among upper-body clothes: T-shirt, shirt, pullover
> and coat. Shirt is worst, at 73% recall. At 28 by 28 pixels they share the
> same silhouette, and what distinguishes them (collars, buttons, zips) is
> small and local. An MLP flattens the image, so it has no notion of
> neighbouring pixels and has to learn 'buttons' separately at every
> position. That's exactly what a CNN fixes.
>
> I also looked at the most confidently wrong predictions. Several are arguably
> label problems: a 'boot' image that shows a pair of shoes, and a 'T-shirt'
> that's a crop top."

## 5. Stretch + biggest insight (4:15 – 4:45)

**Show:** stretch plot (left panel).

> "As a stretch, I went 10 layers deep. With sigmoid, the first layer's gradient
> is a million times smaller than the last layer's, a clean straight line on a
> log plot, and the network never learns. ReLU with He init keeps the gradients
> flat and trains to 87%. One prediction of mine was wrong: I expected large
> sigmoid weights to vanish even faster, but the big weights cancel the small
> derivative. I kept that in the report."

## 6. Limitations (4:45 – 5:00)

> "Limits: an MLP has no spatial prior, so a small CNN would beat this by 2–4
> points. Tuning was one factor at a time, and with three seeds some
> differences, like dropout vs none, are within noise. I report them that way."

---

## If they ask… (backup answers)

| Question | Short answer |
|---|---|
| Why fuse softmax and cross-entropy? | The gradient becomes p − y, which is simple and stable. It avoids the full Jacobian and dividing by tiny p. The forward pass uses log-sum-exp so large logits don't overflow. |
| Why float64 for the gradient check? | float32 rounding with ε = 1e-5 gives errors around 1e-3, which would hide real bugs. |
| Why is the initial loss 2.45–2.61, not 2.30? | Xavier/He make the logits std ≈ 1, not 0. The expected loss is about ln 10 + Var/2. Shrinking the last layer to near zero gives exactly ln 10, and there is a test for that. |
| Why does Adam's first step ≈ η? | Bias correction makes m̂ ≈ g and v̂ ≈ g², so the step is about η·g/\|g\| = η·sign(g). |
| Inverted dropout? | It scales by 1/(1−p) at train time, so evaluation needs no change. |
| Why He for ReLU? | ReLU zeroes half the inputs, so variance 2/n_in keeps the activation variance constant per layer (gain ≈ 1). |
| What went wrong along the way? | See `report/supplementary.pdf`, Appendix B. Highlights: a test expected the wrong initial loss; Adam at η = 10⁶ didn't diverge (its step is ~η·sign(g)); a half-written results file crashed a restart, now fixed with atomic writes. |
| How would you improve it? | A CNN, a learning-rate schedule, augmentation, more seeds, and a joint hyperparameter search. |

**Reproduce everything:** `pip install -r requirements.txt && python -m pytest -q`,
then the commands in `README.md`.
