"""Tests that the attacks respect the threat model and are ordered the way theory says they must be.

An attack that quietly leaves the epsilon ball produces a robustness number that means nothing, and
it is the easiest bug in this area to ship without noticing, because it makes the attack look
strong rather than weak.
"""

import random
import unittest

from data.glyphs import CLASSES, DIM, dataset
from src import attacks
from src.defenses import Defense, Quantized, quantize
from src.model import Net

EPSILON = 0.20


class TestBudget(unittest.TestCase):
    def setUp(self):
        self.inputs, self.labels = dataset(40, seed=61)
        self.net = Net(DIM, 16, CLASSES, seed=8).fit(self.inputs, self.labels, epochs=10, seed=8)
        self.defense = Defense(self.net)
        self.rng = random.Random(4)

    def _assert_inside_ball(self, original, perturbed):
        for base, value in zip(original, perturbed):
            self.assertLessEqual(abs(value - base), EPSILON + 1e-12)
            self.assertGreaterEqual(value, -1e-12)
            self.assertLessEqual(value, 1.0 + 1e-12)

    def test_every_attack_stays_inside_the_ball_and_the_pixel_range(self):
        x, label = self.inputs[0], self.labels[0]
        made = {
            "fgsm": attacks.fgsm_perturb(self.defense, x, label, EPSILON, rng=self.rng),
            "pgd": attacks.pgd_perturb(self.defense, x, label, EPSILON, steps=10, rng=self.rng),
            "random": attacks.random_perturb(
                self.defense, x, label, EPSILON, rng=self.rng, draws=25,
            ),
        }
        for name, perturbed in made.items():
            with self.subTest(attack=name):
                self._assert_inside_ball(x, perturbed)

    def test_zero_budget_changes_nothing(self):
        x, label = self.inputs[1], self.labels[1]
        self.assertEqual(attacks.fgsm_perturb(self.defense, x, label, 0.0, rng=self.rng), list(x))


class TestOrdering(unittest.TestCase):
    """PGD searches the ball FGSM samples once, so on an honest model PGD must not be weaker."""

    def setUp(self):
        self.inputs, self.labels = dataset(80, seed=62)
        self.net = Net(DIM, 16, CLASSES, seed=9).fit(self.inputs, self.labels, epochs=12, seed=9)
        self.defense = Defense(self.net)

    def _accuracy(self, attack):
        rng = random.Random(4)
        return attacks.robust_accuracy(self.defense, self.inputs, self.labels, attack, rng=rng)

    def test_pgd_is_at_least_as_strong_as_fgsm(self):
        rng = random.Random(4)
        fgsm = self._accuracy(
            lambda x, y, _i: attacks.fgsm_perturb(self.defense, x, y, EPSILON, rng=rng),
        )
        pgd = self._accuracy(
            lambda x, y, _i: attacks.pgd_perturb(
                self.defense, x, y, EPSILON, steps=30, rng=rng, random_start=False,
            ),
        )
        self.assertLessEqual(pgd, fgsm)

    def test_gradient_attacks_beat_random_search(self):
        rng = random.Random(4)
        gradient = self._accuracy(
            lambda x, y, _i: attacks.pgd_perturb(self.defense, x, y, EPSILON, steps=30, rng=rng),
        )
        sampled = self._accuracy(
            lambda x, y, _i: attacks.random_perturb(
                self.defense, x, y, EPSILON, rng=rng, draws=50,
            ),
        )
        self.assertLess(gradient, sampled)

    def test_unbounded_attack_reaches_full_success_on_an_honest_model(self):
        rng = random.Random(4)
        surviving = self._accuracy(
            lambda x, y, _i: attacks.pgd_perturb(self.defense, x, y, 1.0, steps=30, rng=rng),
        )
        self.assertEqual(surviving, 0.0)


class TestAdaptive(unittest.TestCase):
    def test_bpda_beats_pgd_against_a_quantised_classifier(self):
        """The central reproduction claim, at test scale rather than article scale."""
        inputs, labels = dataset(80, seed=63)
        net = Net(DIM, 16, CLASSES, seed=10)
        net.fit(inputs, labels, epochs=12, seed=10,
                transform=lambda x, _label, _rng: quantize(x, 8))
        defense = Quantized(net, levels=8)
        rng = random.Random(4)

        pgd = attacks.robust_accuracy(
            defense, inputs, labels,
            lambda x, y, _i: attacks.pgd_perturb(defense, x, y, EPSILON, steps=30, rng=rng),
            rng=rng,
        )
        bpda = attacks.robust_accuracy(
            defense, inputs, labels,
            lambda x, y, _i: attacks.bpda_perturb(defense, x, y, EPSILON, steps=30, rng=rng),
            rng=rng,
        )
        self.assertLess(bpda, pgd - 0.20)


if __name__ == "__main__":
    unittest.main()
