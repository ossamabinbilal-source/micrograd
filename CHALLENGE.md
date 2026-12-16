# Build a neural network library from nothing

Five levels, each harder than the last. Every level ends with checks you can run to prove it works. Do them in order: each one builds on the one before.

## Rules

- Don't rewatch the video or read micrograd's code while you work. Build from what you understand.
- No autograd libraries. You write every gradient yourself.
- The Python standard library is fine throughout. numpy is allowed from Level 4 on, only for storing arrays and doing arithmetic on them.
- PyTorch is allowed only after you finish a level, as a second opinion. Your own checks come first.
- When you get stuck, write down where and why before you look anything up. That note shows you what you hadn't learned yet.

## Level 1: Scalar autograd engine

Build a scalar value type. It records the operations that produced it and can backpropagate gradients through them.

It must support:

- `+`, `-`, `*`, `/`, unary `-`, and raising to a constant power
- the same operations with a plain number on either side (`2 * x`, `1 - x`, `1 / x`)
- `exp`, `log`, `tanh`, `relu` and `sigmoid`, each as a single operation whose backward pass you derive yourself

Also build a **numerical gradient checker**. Nudge each input up and down by a small amount, measure how the output changes, and compare that with what your backward pass says.

**Done when:**

- Your checker agrees with your backward pass (relative error below 1e-6) on at least five expressions you design. One must use the same value twice in one operation (`x * x`). One must reuse a value in two branches that only meet near the end.
- `backward` works on a chain of 10,000 operations without you changing Python's recursion limit.
- If you run the same forward and backward pass twice, resetting gradients in between, you get the same gradients both times.

## Level 2: Multiclass classifier on data you generate

**Data.** Write a generator for a three-armed spiral: three classes, each one an arm curling out from the origin, spaced evenly around it.

- Each arm makes at least one full turn.
- There are at least 100 points per class.
- Each point's angle gets random noise.
- A separate test set comes from a different random seed, and you never train on it.

**Model.** A multi-layer network built on your scalar engine, with ReLU hidden layers and 3 outputs (one score per class). Choose your weight initialization on purpose, and write one sentence on why you chose it.

**Loss.** Softmax followed by cross-entropy, averaged over a batch. It must be numerically stable: for the scores `[1000, 0, -1000]` it must return a finite number. That number is about 0 if the true class is the first one, and about 2000 if it is the third.

**Training.** Mini-batch gradient descent: each step uses a random batch, not the whole training set. Expect it to be slow. Level 4 fixes that.

**Done when:**

- Test accuracy is at least 90%.
- You print the decision regions as a text grid in the terminal (one character per class), and the spiral arms are visible in it.

## Level 3: Optimizers

Write each optimizer as an object that takes your list of parameters: plain SGD, SGD with momentum, and Adam (including its bias correction). Add a learning-rate schedule and L2 weight decay.

**Done when:**

- Starting from the same seed and the same initial weights, you have a loss-per-step table or plot for all three optimizers on the spiral.
- On Adam's first step, every parameter moves by about the learning rate, no matter how large its gradient is. Check this, and be able to explain why it happens.
- Adam gets test accuracy to at least 97%.

## Level 4: Tensor autograd

Your scalar engine creates one object for every number, which is slow. Rewrite it so each node holds a whole array, using numpy for the arithmetic.

It must support:

- matrix multiplication
- elementwise operations with broadcasting
- sum and mean along an axis
- reshape and transpose
- `exp`, `log` and `relu`
- a numerically stable softmax cross-entropy

Broadcasting is the hard part. When you add a bias of shape `(3,)` to a batch of shape `(32, 3)`, the bias's gradient must come back with shape `(3,)`.

**Done when:**

- Your gradient checker, extended to arrays, passes on every operation, including the broadcasting cases.
- Given identical weights and the same batch, the tensor engine produces the same loss and gradients as your scalar engine (relative difference below 1e-9).
- A training step on the spiral runs at least 50 times faster than on the scalar engine. Time it to show this.

## Level 5: MNIST

MNIST is 70,000 images of handwritten digits, each 28 × 28 pixels.

- Download the four original MNIST `.gz` files and parse their binary format (IDX) yourself. Don't use a dataset loader. The original site is often down, so use a mirror.
- Train a network on your tensor engine using your Adam.

**Done when:**

- Accuracy on the 10,000 test images is at least 97%.
- You print ten test images your model got wrong as text art, each labelled with its predicted digit and its true digit.

## Beyond (optional)

- Dropout, with separate training and evaluation modes.
- Batch normalization, with its backward pass derived by hand.
- A 2D convolution layer and its backward pass, without calling any library convolution. Use it to pass 99% on MNIST.
- Save trained weights to a file format you design, then load them back.
