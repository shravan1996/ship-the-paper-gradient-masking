"""A two-layer ReLU network with hand-written gradients.

Small enough that the whole attack suite runs on a laptop CPU with no third-party packages, and
explicit enough that the one interesting derivative in this repository, the gradient of the loss
with respect to the *input*, is visible on the page rather than hidden inside a framework.

That visibility is the point. The difference between an honest white-box attack and the adaptive
attack of Athalye et al. section 4.1 is one line in the backward pass, and a framework normally
hides which line it is.
"""

import math
import random


def _matvec(matrix, vector):
    return [sum(w * v for w, v in zip(row, vector)) for row in matrix]


def _matvec_t(matrix, vector):
    """matrix^T @ vector, without materialising the transpose."""
    out = [0.0] * len(matrix[0])
    for row, scale in zip(matrix, vector):
        if scale == 0.0:
            continue
        for index, weight in enumerate(row):
            out[index] += weight * scale
    return out


def softmax(logits):
    top = max(logits)
    exps = [math.exp(value - top) for value in logits]
    total = sum(exps)
    return [value / total for value in exps]


class Net:
    """dim -> hidden (ReLU) -> classes (softmax), trained with plain SGD."""

    def __init__(self, dim, hidden, classes, seed=0):
        rng = random.Random(seed)
        scale1 = math.sqrt(2.0 / dim)
        scale2 = math.sqrt(2.0 / hidden)
        self.w1 = [[rng.gauss(0.0, scale1) for _ in range(dim)] for _ in range(hidden)]
        self.b1 = [0.0] * hidden
        self.w2 = [[rng.gauss(0.0, scale2) for _ in range(hidden)] for _ in range(classes)]
        self.b2 = [0.0] * classes

    def forward(self, x):
        """Return (probabilities, cache) where the cache carries what the backward pass needs."""
        z1 = [value + bias for value, bias in zip(_matvec(self.w1, x), self.b1)]
        a1 = [value if value > 0.0 else 0.0 for value in z1]
        z2 = [value + bias for value, bias in zip(_matvec(self.w2, a1), self.b2)]
        return softmax(z2), (z1, a1)

    def logits(self, x):
        probs, _ = self.forward(x)
        return probs

    def predict(self, x):
        probs, _ = self.forward(x)
        return max(range(len(probs)), key=probs.__getitem__)

    def input_grad(self, x, label):
        """d(cross-entropy loss) / dx. The quantity every gradient-based attack ascends."""
        probs, (z1, _) = self.forward(x)
        dz2 = list(probs)
        dz2[label] -= 1.0
        da1 = _matvec_t(self.w2, dz2)
        dz1 = [value if z > 0.0 else 0.0 for value, z in zip(da1, z1)]
        return _matvec_t(self.w1, dz1)

    def _step(self, x, label, rate):
        probs, (z1, a1) = self.forward(x)
        dz2 = list(probs)
        dz2[label] -= 1.0

        da1 = _matvec_t(self.w2, dz2)
        dz1 = [value if z > 0.0 else 0.0 for value, z in zip(da1, z1)]

        for row, grad in zip(self.w2, dz2):
            if grad == 0.0:
                continue
            for index, activation in enumerate(a1):
                row[index] -= rate * grad * activation
        for index, grad in enumerate(dz2):
            self.b2[index] -= rate * grad

        for row, grad in zip(self.w1, dz1):
            if grad == 0.0:
                continue
            for index, value in enumerate(x):
                row[index] -= rate * grad * value
        for index, grad in enumerate(dz1):
            self.b1[index] -= rate * grad

        return -math.log(max(probs[label], 1e-12))

    def fit(self, inputs, labels, epochs=30, rate=0.06, seed=0, transform=None):
        """SGD.

        `transform(x, label, rng)` lets a defence train on the inputs it will see at test time.
        Adversarial training is just a transform that returns the worst point in the ball, which
        is the whole content of Madry et al. 2018 once the optimiser is written down.
        """
        rng = random.Random(seed)
        order = list(range(len(inputs)))
        for epoch in range(epochs):
            rng.shuffle(order)
            decayed = rate / (1.0 + 0.03 * epoch)
            for index in order:
                x, label = inputs[index], labels[index]
                if transform is not None:
                    x = transform(x, label, rng)
                self._step(x, label, decayed)
        return self


def accuracy(predict, inputs, labels):
    correct = sum(1 for x, y in zip(inputs, labels) if predict(x) == y)
    return correct / len(inputs)
