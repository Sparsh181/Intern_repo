# Explanation: Neural Network From Scratch on Fashion-MNIST

This is a short written explanation of what I built, how I checked it is
correct, and what I found. Every number below comes from the files in the
`results/` folder. The full write-up is in `report/report.pdf`, and
`README.md` explains how to run everything.

## The problem

The task was to build a neural network for Fashion-MNIST using only NumPy,
without PyTorch, TensorFlow or any automatic differentiation. I implemented a
multilayer perceptron with two hidden layers (784 → 256 → 128 → 10, about
235,000 parameters), ReLU activations and a softmax cross-entropy output. All
of the model code is in the `nn/` folder.

I split the 60,000 training images into 50,000 for training and 10,000 for
validation. Every choice (learning rate, initialisation, regularisation) was
made on validation, and the 10,000 test images were used exactly once, for the
final model.

## How I showed the backpropagation is correct

I derived the gradients by hand first (report §2). For softmax combined with
cross-entropy, the gradient with respect to the logits simplifies to
(p − y)/N. The rest of the backward pass is the chain rule through the linear
and ReLU layers.

I then checked every gradient numerically with centred finite differences in
64-bit precision. The worst relative error across all six weight and bias
tensors is about 7 × 10⁻¹⁰, well below the usual 10⁻⁷ threshold. To show the
check can actually catch mistakes, I also broke the code on purpose by removing
the division by the batch size. The error jumped to 0.88, which matches the
value (N − 1)/(N + 1) predicted for a batch of 16. The numbers are in
`results/gradcheck.json`.

Before training I also confirmed that the network can overfit 100 images to
100% accuracy, and that the same seed (with the same number of CPU threads)
gives exactly the same run. The 74 tests in `tests/` cover all of this.

## Results

The plots for each experiment are in `results/` (`e1_optimizers.png` to
`e4_regularization.png`), and the exact numbers are in the matching
`*_summary.json` files. All accuracies are on validation, averaged over three
seeds.

- **SGD vs Adam** (`e1_optimizers.png`): Adam learns faster, reaching 88% in
  about 5 epochs where SGD needs about 10. After 20 epochs the gap is small:
  Adam 89.7%, SGD 89.2%. SGD at learning rate 0.1 and SGD with momentum at
  0.01 give almost identical curves, because momentum 0.9 multiplies the
  effective step by 10. What momentum adds is a smoother path.
- **Learning rate** (`e2_lr_sweep.png`): Adam works well anywhere from 10⁻⁴ to
  10⁻², because it normalises each step. Plain SGD is much more sensitive and
  collapses to 22% at a learning rate of 1.
- **Initialisation** (`e3_init.png`): with all-zero weights the network stays
  at chance (10%). This is stronger than the usual symmetry problem: with ReLU
  every hidden activation is zero, so no gradient reaches the hidden layers and
  only the output bias learns. Xavier and He initialisation both work, with no
  real difference at this depth.
- **Regularisation** (`e4_regularization.png`): without regularisation the gap
  between training and validation accuracy grows to about 6%. L2 and dropout
  both shrink it in proportion to their strength, but the strongest settings
  underfit and lose about 1% of accuracy. A smaller gap did not mean better
  accuracy.

The final model uses dropout 0.2 with Adam, chosen on validation, and trained
for 30 epochs. It reaches **89.4% test accuracy** (90.0% on validation). Its
details are in `results/error_analysis.json`.

## Error analysis

The confusion matrix is in `results/confusion_matrix.png`, and examples of
the most common mistakes are in `results/misclassified.png`.

Almost all the errors are among upper-body clothing: T-shirt, shirt, pullover
and coat. Shirt is the hardest class, with 73% recall. At 28 × 28 pixels these
items share the same outline, and what tells them apart (a collar, buttons, a
zip) is small and local. An MLP flattens the image into 784 separate numbers,
so it has no idea which pixels are next to each other and has to learn a
feature like "buttons down the middle" separately at every position. A
convolutional network is designed to fix exactly this.

Some of the most confident mistakes (`results/confident_mistakes.png`) look
like labelling issues rather than model errors, for example a "boot" image
that shows a pair of shoes, and a "T-shirt" that is a crop top.

## Stretch: vanishing and exploding gradients

I also built a deeper network with 10 hidden layers
(`results/stretch_vanishing.png`). With sigmoid activations, the gradient at
the first layer is about a million times smaller than at the last layer, so the
network never learns. With ReLU and He initialisation the gradients stay about
the same size through every layer, and the network trains to 87%. Doubling the
initial weight scale makes the gradients explode and training fails
immediately.

One of my predictions turned out wrong: I expected sigmoid with large weights
to vanish even faster, but the large weights cancel out the sigmoid's small
slope. I kept this result in the report.

## Limitations

An MLP has no built-in sense of image structure, so a small convolutional
network would likely do 2 to 4 points better. I tuned one setting at a time,
with a fixed number of epochs and no learning-rate schedule or data
augmentation. With three seeds, some differences (dropout vs no regularisation,
Xavier vs He) are within noise, and I report them that way.

What went wrong during the project and how I fixed each problem is listed in
`report/supplementary.pdf`, Appendix B.
