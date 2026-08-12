"""Four classifiers under test: one bare, two that mask gradients, one that does not.

Each defence exposes the same three things an attacker needs: a prediction, an input gradient, and
a statement of what the input gradient is *allowed* to know. The last one is where the whole
experiment lives.

Two of the defences here are the load-bearing part of a real published family, reduced until it
fits in a file:

  quantized   input discretisation, as in Buckman et al. 2018 (thermometer encoding). Rounding has
              zero derivative almost everywhere, so an honest white-box gradient is zero. Athalye
              et al. call this shattered gradients, section 3.
  randomized  a random input shift redrawn on every forward pass, as in Xie et al. 2018. The
              gradient exists but is a sample, not the thing you wanted. Stochastic gradients,
              section 3.

Neither is a straw man and neither is a defence I invented. Both were published, both reported
white-box robustness, and both were circumvented by the techniques in section 4.
"""

from src.model import Net, accuracy  # noqa: F401  (re-exported for convenience)

TRIALS = 5  # draws used to score a stochastic classifier
MAJORITY = 3  # a point counts as correctly classified if it survives this many draws


def quantize(x, levels):
    """Round each pixel to one of `levels` evenly spaced values in [0, 1]."""
    steps = levels - 1
    return [round(value * steps) / steps for value in x]


class Defense:
    """Identity preprocessing and an honest gradient. The baseline, and the parent of the rest."""

    name = "undefended"
    stochastic = False
    #: True when the honest white-box gradient of this pipeline is identically zero.
    zero_gradient = False

    def __init__(self, net):
        self.net = net

    def preprocess(self, x, rng=None):
        return x

    def predict(self, x, rng=None):
        return self.net.predict(self.preprocess(x, rng))

    def score(self, inputs, labels, rng=None):
        """Fraction correctly classified, using the defence's own decision rule."""
        if not self.stochastic:
            return accuracy(lambda x: self.predict(x), inputs, labels)
        correct = 0
        for x, label in zip(inputs, labels):
            hits = sum(1 for _ in range(TRIALS) if self.predict(x, rng) == label)
            correct += 1 if hits >= MAJORITY else 0
        return correct / len(inputs)

    def input_grad(self, x, label, rng=None, straight_through=False, samples=1):
        return self.net.input_grad(x, label)


class Quantized(Defense):
    """f(q(x)) where q rounds to a grid. The honest input gradient is zero everywhere."""

    name = "quantized"
    zero_gradient = True

    def __init__(self, net, levels=8):
        super().__init__(net)
        self.levels = levels

    def preprocess(self, x, rng=None):
        return quantize(x, self.levels)

    def input_grad(self, x, label, rng=None, straight_through=False, samples=1):
        if not straight_through:
            # d(round)/dx is 0 almost everywhere, and an autodiff framework reports exactly this.
            return [0.0] * len(x)
        # Backward Pass Differentiable Approximation, Athalye et al. section 4.1.1: treat the
        # preprocessor as the identity on the backward pass, and evaluate the real gradient of the
        # network at the preprocessed point.
        return self.net.input_grad(self.preprocess(x), label)


class Randomized(Defense):
    """f(t(x)), t a random translation redrawn per forward pass.

    Xie et al. 2018 randomly resize and pad the image before classifying it. On a 6x6 grid the same
    idea is a random shift of at most one pixel in each axis: nine possible transformations, one
    drawn per forward pass. The gradient still exists, but it is the gradient of one draw, and it
    points somewhere unhelpful for the other eight. That is what makes it a stochastic gradient
    rather than a shattered one.
    """

    name = "randomized"
    stochastic = True

    def __init__(self, net, grid=6, reach=1):
        super().__init__(net)
        self.grid = grid
        self.reach = reach

    def _shift(self, x, rng):
        return self._translate(x, rng.randint(-self.reach, self.reach),
                              rng.randint(-self.reach, self.reach))

    def _translate(self, x, down, right):
        grid = self.grid
        out = [0.0] * (grid * grid)
        for row in range(grid):
            source_row = row - down
            if not 0 <= source_row < grid:
                continue
            for col in range(grid):
                source_col = col - right
                if 0 <= source_col < grid:
                    out[row * grid + col] = x[source_row * grid + source_col]
        return out

    def preprocess(self, x, rng=None):
        return x if rng is None else self._shift(x, rng)

    def input_grad(self, x, label, rng=None, straight_through=False, samples=1):
        """Average the exact per-draw gradient over `samples` draws of the translation.

        samples == 1 is what a paper reports when it runs PGD against a randomised defence.
        samples > 1 is Expectation over Transformation, Athalye et al. section 4.2, which is valid
        because the gradient of an expectation is the expectation of the gradient.

        The chain rule matters here. A translation is a linear map, and its transpose is the
        reverse translation with zero fill, so the gradient measured at the shifted point has to be
        shifted *back* before it describes a direction in the original pixels. Skipping that step
        would manufacture a masked gradient by accident, which is the one mistake this repository
        cannot afford to make.
        """
        total = [0.0] * len(x)
        for _ in range(samples):
            down = rng.randint(-self.reach, self.reach)
            right = rng.randint(-self.reach, self.reach)
            grad = self.net.input_grad(self._translate(x, down, right), label)
            for index, value in enumerate(self._translate(grad, -down, -right)):
                total[index] += value
        return [value / samples for value in total]


class AdversariallyTrained(Defense):
    """No preprocessing at all. The robustness, if any, is in the weights."""

    name = "adv-trained"


def train_all(
    train_x, train_y, dim, hidden, classes,
    seed=1, epochs=30, levels=8, reach=1, train_epsilon=0.20, train_steps=5,
):
    """Train one network per defence, each on the inputs it will actually see at test time."""
    from src.attacks import pgd_perturb

    bare = Net(dim, hidden, classes, seed=seed).fit(train_x, train_y, epochs=epochs, seed=seed)

    quant = Net(dim, hidden, classes, seed=seed + 1).fit(
        train_x, train_y, epochs=epochs, seed=seed,
        transform=lambda x, _label, _rng: quantize(x, levels),
    )

    noisy = Randomized(Net(dim, hidden, classes, seed=seed + 2), reach=reach)
    noisy.net.fit(
        train_x, train_y, epochs=epochs, seed=seed,
        transform=lambda x, _label, rng: noisy._shift(x, rng),
    )

    # Madry et al. 2018: train on the worst point inside the ball instead of on the point itself.
    hardened = AdversariallyTrained(Net(dim, hidden, classes, seed=seed + 3))
    hardened.net.fit(
        train_x, train_y, epochs=epochs, seed=seed,
        transform=lambda x, label, rng: pgd_perturb(
            hardened, x, label, epsilon=train_epsilon, steps=train_steps, rng=rng,
        ),
    )

    return {
        "undefended": Defense(bare),
        "quantized": Quantized(quant, levels=levels),
        "randomized": noisy,
        "adv-trained": hardened,
    }
