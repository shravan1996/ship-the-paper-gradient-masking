"""The hand-written backward pass has to be right, or nothing downstream means anything.

Every attack in this repository ascends the input gradient. If that gradient were wrong, the
undefended model would look robust and the whole experiment would be a study of my own bug. So the
first test compares the analytic input gradient against a central finite difference.
"""

import math
import unittest

from data.glyphs import CLASSES, DIM, dataset
from src.model import Net, softmax


def loss_at(net, x, label):
    probs, _ = net.forward(x)
    return -math.log(max(probs[label], 1e-12))


def finite_difference(net, x, label, step=1e-6):
    grad = []
    for index in range(len(x)):
        up, down = list(x), list(x)
        up[index] += step
        down[index] -= step
        grad.append((loss_at(net, up, label) - loss_at(net, down, label)) / (2 * step))
    return grad


class TestModel(unittest.TestCase):
    def setUp(self):
        self.inputs, self.labels = dataset(60, seed=99)
        self.net = Net(DIM, 12, CLASSES, seed=3).fit(
            self.inputs, self.labels, epochs=8, seed=3,
        )

    def test_input_gradient_matches_finite_difference(self):
        for x, label in list(zip(self.inputs, self.labels))[:5]:
            analytic = self.net.input_grad(x, label)
            numeric = finite_difference(self.net, x, label)
            worst = max(abs(a - n) for a, n in zip(analytic, numeric))
            self.assertLess(worst, 1e-4, f"input gradient is wrong by {worst}")

    def test_softmax_is_a_distribution(self):
        probs = softmax([3.0, -1.0, 0.5, 12.0])
        self.assertAlmostEqual(sum(probs), 1.0, places=12)
        self.assertTrue(all(value > 0.0 for value in probs))

    def test_softmax_survives_large_logits(self):
        # Without the max subtraction this overflows, and every attack silently stops working.
        probs = softmax([1000.0, 0.0, -1000.0, 5.0])
        self.assertAlmostEqual(sum(probs), 1.0, places=12)

    def test_training_learns_something(self):
        correct = sum(
            1 for x, y in zip(self.inputs, self.labels) if self.net.predict(x) == y
        )
        self.assertGreater(correct / len(self.inputs), 0.5)


if __name__ == "__main__":
    unittest.main()
