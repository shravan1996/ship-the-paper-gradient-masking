"""The five diagnostic signs of Athalye et al. section 3, written as a suite that can fail a build.

The paper states them as things a careful reviewer should notice. Each one is a comparison between
two numbers you already have, which is why the whole suite costs an evaluation run and no research.

Every sign compares an *expectation that follows from the threat model* against what was measured:

  1. iterative attacks are strictly stronger than one-step attacks, so one-step winning is a bug
  2. white-box is a superset of black-box, so transfer winning is a bug
  3. an unbounded attack must reach 100% success, so a surviving point is a bug
  4. random search must be weaker than gradient descent, so random search winning is a bug
  5. a larger budget must not lower attack success, and a much larger budget must raise it

None of them proves a defence is broken. Each says the reported number is not a lower bound on what
an attacker can do, which for a production claim is the same problem.
"""

#: Slack allowed before a comparison counts as a real reversal, in accuracy points.
TOLERANCE = 0.02

#: Attack success an unbounded attack must reach before sign 3 stays quiet.
UNBOUNDED_TARGET = 1.0

#: Extra attack success a large budget increase must buy before sign 5 stays quiet.
BUDGET_GAIN = 0.50


def _sign(name, fired, expectation, observed, detail):
    return {
        "sign": name,
        "fired": bool(fired),
        "expectation": expectation,
        "observed": observed,
        "detail": detail,
    }


def one_step_beats_iterative(acc_fgsm, acc_pgd):
    return _sign(
        "one-step attacks beat iterative attacks",
        acc_fgsm < acc_pgd - TOLERANCE,
        "robust accuracy under FGSM >= robust accuracy under PGD",
        {"fgsm": acc_fgsm, "pgd": acc_pgd},
        "PGD searches the same ball FGSM samples once, so PGD cannot be weaker unless its "
        "optimisation is stuck.",
    )


def transfer_beats_white_box(acc_transfer, acc_fgsm, acc_pgd):
    best_white_box = min(acc_fgsm, acc_pgd)
    return _sign(
        "black-box transfer beats white-box attacks",
        acc_transfer < best_white_box - TOLERANCE,
        "robust accuracy under transfer >= robust accuracy under the best white-box attack",
        {"transfer": acc_transfer, "best_white_box": best_white_box},
        "The black-box threat model is a strict subset of the white-box one, so a black-box attack "
        "winning means the white-box attack is not using the gradient it was given.",
    )


def unbounded_attack_survives(acc_unbounded):
    success = 1.0 - acc_unbounded
    return _sign(
        "an unbounded attack does not reach full success",
        success < UNBOUNDED_TARGET - TOLERANCE,
        "attack success = 100% when the perturbation budget covers the whole input range",
        {"success": success, "robust_accuracy": acc_unbounded},
        "With an unlimited budget the attacker can hand the model any input at all, so every point "
        "that survives is a failure of the attack, not of the attacker.",
    )


def random_search_beats_gradients(acc_random, acc_fgsm, acc_pgd):
    best_gradient = min(acc_fgsm, acc_pgd)
    return _sign(
        "random search beats gradient descent",
        acc_random < best_gradient - TOLERANCE,
        "robust accuracy under random sampling >= robust accuracy under gradient attacks",
        {"random": acc_random, "best_gradient": best_gradient},
        "Sampling the ball uniformly is the weakest attack available. Beating gradient descent "
        "means the gradient is pointing somewhere useless.",
    )


def budget_does_not_help(sweep):
    """`sweep` is a list of (epsilon, robust_accuracy) in increasing epsilon order."""
    successes = [(eps, 1.0 - acc) for eps, acc in sweep]
    reversals = [
        {"from": successes[i][0], "to": successes[i + 1][0],
         "success_from": successes[i][1], "success_to": successes[i + 1][1]}
        for i in range(len(successes) - 1)
        if successes[i + 1][1] < successes[i][1] - TOLERANCE
    ]
    gain = successes[-1][1] - successes[0][1]
    return _sign(
        "a larger budget does not buy a stronger attack",
        bool(reversals) or gain < BUDGET_GAIN,
        "attack success rises monotonically with epsilon, and rises a lot over a large increase",
        {"gain": gain, "reversals": reversals, "sweep": [list(pair) for pair in sweep]},
        "A bigger ball contains every point the smaller ball contained, so success cannot fall. "
        "If it barely rises, the search is not finding what the ball holds.",
    )


def run(measurements):
    """Apply all five signs to one defence's measurements and return the verdict plus the evidence.

    `measurements` needs: fgsm, pgd, transfer, random, unbounded, sweep.
    """
    signs = [
        one_step_beats_iterative(measurements["fgsm"], measurements["pgd"]),
        transfer_beats_white_box(
            measurements["transfer"], measurements["fgsm"], measurements["pgd"],
        ),
        unbounded_attack_survives(measurements["unbounded"]),
        random_search_beats_gradients(
            measurements["random"], measurements["fgsm"], measurements["pgd"],
        ),
        budget_does_not_help(measurements["sweep"]),
    ]
    fired = [sign["sign"] for sign in signs if sign["fired"]]
    return {
        "signs": signs,
        "fired": fired,
        "fired_count": len(fired),
        # The gate a CI job would actually read.
        "verdict": "reject" if fired else "accept",
    }
