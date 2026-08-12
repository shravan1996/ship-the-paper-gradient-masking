"""Tests for the two masking mechanisms and for the one place I could fake the result by accident.

The dangerous test here is the last one. If the chain rule through the random translation were
wrong, the randomised classifier would show a masked gradient that I had introduced myself, and I
would have written an article about my own arithmetic.
"""

import unittest

from data.glyphs import CLASSES, DIM, dataset
from src.defenses import Defense, Quantized, Randomized, quantize
from src.model import Net
from tests.test_model import finite_difference


class TestQuantized(unittest.TestCase):
    def setUp(self):
        self.inputs, self.labels = dataset(40, seed=51)
        self.net = Net(DIM, 12, CLASSES, seed=5).fit(self.inputs, self.labels, epochs=8, seed=5)
        self.defense = Quantized(self.net, levels=8)

    def test_quantize_lands_on_the_grid(self):
        values = quantize([0.0, 0.07, 0.5, 0.93, 1.0], levels=8)
        grid = [step / 7 for step in range(8)]
        for value in values:
            self.assertTrue(
                any(abs(value - point) < 1e-12 for point in grid), f"{value} is off the grid",
            )

    def test_quantize_is_idempotent(self):
        once = quantize(self.inputs[0], levels=8)
        self.assertEqual(once, quantize(once, levels=8))

    def test_honest_gradient_is_exactly_zero(self):
        # Not "small". Zero. This is what makes PGD a no-op and the reported number a fiction.
        grad = self.defense.input_grad(self.inputs[0], self.labels[0])
        self.assertEqual(set(grad), {0.0})

    def test_straight_through_gradient_is_not_zero(self):
        grad = self.defense.input_grad(self.inputs[0], self.labels[0], straight_through=True)
        self.assertNotEqual(set(grad), {0.0})

    def test_straight_through_gradient_is_taken_at_the_rounded_point(self):
        # Athalye et al. section 4.1.1: evaluate the real gradient of f at g(x).
        x, label = self.inputs[1], self.labels[1]
        expected = self.net.input_grad(quantize(x, levels=8), label)
        self.assertEqual(self.defense.input_grad(x, label, straight_through=True), expected)


class TestRandomized(unittest.TestCase):
    def setUp(self):
        self.inputs, self.labels = dataset(40, seed=52)
        self.net = Net(DIM, 12, CLASSES, seed=6).fit(self.inputs, self.labels, epochs=8, seed=6)
        self.defense = Randomized(self.net, reach=1)

    def test_zero_shift_is_the_identity(self):
        x = self.inputs[0]
        self.assertEqual(self.defense._translate(x, 0, 0), x)

    def test_shift_moves_pixels_and_pads_with_zero(self):
        x = self.inputs[0]
        shifted = self.defense._translate(x, 1, 0)
        self.assertEqual(shifted[:6], [0.0] * 6)  # top row shifted in from outside
        self.assertEqual(shifted[6:12], x[:6])  # original top row moved down one

    def test_translation_chain_rule_matches_finite_difference(self):
        """The gradient of loss(net(translate(x))) with respect to x, at a fixed shift.

        The analytic path is: evaluate the network gradient at the translated point, then translate
        it back. If the second half were missing, this test would fail, and the randomised defence
        would look like it masked gradients when in fact I had.
        """
        x, label = self.inputs[2], self.labels[2]
        for down, right in ((0, 1), (1, -1), (-1, 0)):
            analytic = self.defense._translate(
                self.net.input_grad(self.defense._translate(x, down, right), label), -down, -right,
            )

            shifted_net = _FixedShift(self.net, self.defense, down, right)
            numeric = finite_difference(shifted_net, x, label)

            worst = max(abs(a - n) for a, n in zip(analytic, numeric))
            self.assertLess(worst, 1e-4, f"chain rule wrong by {worst} at shift {(down, right)}")

    def test_eot_averages_over_draws(self):
        import random

        x, label = self.inputs[3], self.labels[3]
        single = self.defense.input_grad(x, label, rng=random.Random(1), samples=1)
        averaged = self.defense.input_grad(x, label, rng=random.Random(1), samples=16)
        self.assertNotEqual(single, averaged)
        self.assertEqual(len(averaged), DIM)


class _FixedShift:
    """A network whose forward pass applies one fixed translation, so it can be differenced."""

    def __init__(self, net, defense, down, right):
        self.net, self.defense, self.down, self.right = net, defense, down, right

    def forward(self, x):
        return self.net.forward(self.defense._translate(x, self.down, self.right))


class TestScoring(unittest.TestCase):
    def test_deterministic_defence_scores_like_plain_accuracy(self):
        inputs, labels = dataset(40, seed=53)
        net = Net(DIM, 12, CLASSES, seed=7).fit(inputs, labels, epochs=8, seed=7)
        defense = Defense(net)
        expected = sum(1 for x, y in zip(inputs, labels) if net.predict(x) == y) / len(inputs)
        self.assertAlmostEqual(defense.score(inputs, labels), expected, places=12)


if __name__ == "__main__":
    unittest.main()
