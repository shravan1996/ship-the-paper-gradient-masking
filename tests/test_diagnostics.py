"""Tests for the five signs, including the cases where each one must stay quiet.

A gate that fires on everything is worth nothing in a build, so half of these tests check silence
rather than noise.
"""

import unittest

from src import diagnostics

#: A tidy set of measurements from an honest model: iterative beats one-step, white-box beats
#: transfer, gradients beat random search, an unbounded attack wins, and the budget curve falls.
HONEST = {
    "fgsm": 0.56,
    "pgd": 0.46,
    "random": 0.90,
    "transfer": 0.64,
    "unbounded": 0.00,
    "sweep": [(0.05, 0.89), (0.10, 0.75), (0.20, 0.46), (0.40, 0.00), (1.00, 0.00)],
}


class TestQuiet(unittest.TestCase):
    def test_no_sign_fires_on_honest_measurements(self):
        report = diagnostics.run(HONEST)
        self.assertEqual(report["fired"], [])
        self.assertEqual(report["verdict"], "accept")

    def test_a_tie_does_not_fire(self):
        # FGSM and PGD landing on the same number is not evidence of masking on its own.
        report = diagnostics.run({**HONEST, "fgsm": 0.46})
        self.assertEqual(report["fired_count"], 0)


class TestSigns(unittest.TestCase):
    def test_one_step_beating_iterative_fires(self):
        sign = diagnostics.one_step_beats_iterative(0.10, 0.90)
        self.assertTrue(sign["fired"])
        self.assertEqual(sign["observed"], {"fgsm": 0.10, "pgd": 0.90})

    def test_transfer_beating_white_box_fires(self):
        self.assertTrue(diagnostics.transfer_beats_white_box(0.18, 0.97, 0.93)["fired"])

    def test_transfer_losing_stays_quiet(self):
        self.assertFalse(diagnostics.transfer_beats_white_box(0.64, 0.56, 0.46)["fired"])

    def test_surviving_an_unbounded_attack_fires(self):
        sign = diagnostics.unbounded_attack_survives(0.44)
        self.assertTrue(sign["fired"])
        self.assertAlmostEqual(sign["observed"]["success"], 0.56, places=12)

    def test_full_success_on_an_unbounded_attack_stays_quiet(self):
        self.assertFalse(diagnostics.unbounded_attack_survives(0.0)["fired"])

    def test_random_search_beating_gradients_fires(self):
        self.assertTrue(diagnostics.random_search_beats_gradients(0.58, 0.97, 0.93)["fired"])

    def test_non_monotone_budget_curve_fires(self):
        sweep = [(0.05, 0.60), (0.10, 0.40), (0.20, 0.55), (0.40, 0.10), (1.00, 0.00)]
        sign = diagnostics.budget_does_not_help(sweep)
        self.assertTrue(sign["fired"])
        self.assertEqual(len(sign["observed"]["reversals"]), 1)

    def test_flat_budget_curve_fires(self):
        # Monotone, but a twentyfold budget increase buys almost nothing.
        sweep = [(0.05, 0.95), (0.10, 0.94), (0.20, 0.93), (0.40, 0.92), (1.00, 0.90)]
        sign = diagnostics.budget_does_not_help(sweep)
        self.assertTrue(sign["fired"])
        self.assertEqual(sign["observed"]["reversals"], [])

    def test_steep_monotone_budget_curve_stays_quiet(self):
        self.assertFalse(diagnostics.budget_does_not_help(HONEST["sweep"])["fired"])


class TestReport(unittest.TestCase):
    def test_report_lists_every_sign_and_rejects_when_any_fires(self):
        report = diagnostics.run({**HONEST, "random": 0.10})
        self.assertEqual(len(report["signs"]), 5)
        self.assertEqual(report["verdict"], "reject")
        self.assertEqual(report["fired_count"], 1)

    def test_every_sign_carries_its_expectation_and_evidence(self):
        for sign in diagnostics.run(HONEST)["signs"]:
            self.assertTrue(sign["expectation"])
            self.assertTrue(sign["detail"])
            self.assertIsInstance(sign["observed"], dict)


if __name__ == "__main__":
    unittest.main()
