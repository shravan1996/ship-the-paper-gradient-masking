"""The attack suite: two standard attacks, two adaptive ones, and two that use no gradient at all.

Every attack here is bounded by the same L-infinity budget and stays inside [0, 1], so the numbers
they produce are comparable. The only thing that varies is how much the attacker is allowed to
know about the defence, which is the axis the whole paper is about.

  fgsm     one signed gradient step (Goodfellow et al. 2015)
  pgd      random start plus `steps` signed steps, projected back into the ball (Madry et al. 2018)
  bpda     pgd, but the backward pass treats a non-differentiable layer as the identity
  eot      pgd, but each step averages the gradient over several draws of the defence's randomness
  random   uniform sampling inside the ball, no gradient
  transfer perturbations computed on a different model entirely
"""

import random


def _project(x, original, epsilon):
    """Clip back into the L-infinity ball around `original`, then into the pixel range."""
    out = []
    for value, base in zip(x, original):
        low = max(0.0, base - epsilon)
        high = min(1.0, base + epsilon)
        out.append(low if value < low else high if value > high else value)
    return out


def _sign_step(x, grad, size):
    return [
        value + size * (1.0 if g > 0.0 else -1.0 if g < 0.0 else 0.0)
        for value, g in zip(x, grad)
    ]


def fgsm_perturb(defense, x, label, epsilon, rng=None, straight_through=False, samples=1):
    grad = defense.input_grad(x, label, rng=rng, straight_through=straight_through, samples=samples)
    return _project(_sign_step(x, grad, epsilon), x, epsilon)


def pgd_perturb(
    defense, x, label, epsilon, steps=30, rng=None,
    straight_through=False, samples=1, random_start=True,
):
    """Projected gradient descent with the step size Madry et al. use: 2.5 * epsilon / steps."""
    size = 2.5 * epsilon / steps
    if random_start and rng is not None:
        current = _project([value + rng.uniform(-epsilon, epsilon) for value in x], x, epsilon)
    else:
        current = list(x)

    for _ in range(steps):
        grad = defense.input_grad(
            current, label, rng=rng, straight_through=straight_through, samples=samples,
        )
        current = _project(_sign_step(current, grad, size), x, epsilon)
    return current


def bpda_perturb(defense, x, label, epsilon, steps=30, rng=None):
    """Athalye et al. section 4.1. Identical to pgd except for one flag in the backward pass."""
    return pgd_perturb(defense, x, label, epsilon, steps=steps, rng=rng, straight_through=True)


def eot_perturb(defense, x, label, epsilon, steps=30, rng=None, samples=8):
    """Athalye et al. section 4.2. Identical to pgd except that the gradient is an average."""
    return pgd_perturb(defense, x, label, epsilon, steps=steps, rng=rng, samples=samples)


def random_perturb(defense, x, label, epsilon, rng, draws=200):
    """Brute-force sampling in the ball. The paper's fourth diagnostic sign, as an attack."""
    for _ in range(draws):
        candidate = _project([value + rng.uniform(-epsilon, epsilon) for value in x], x, epsilon)
        if _misclassified(defense, candidate, label, rng):
            return candidate
    return list(x)


def _misclassified(defense, candidate, label, rng):
    """Use the defence's own decision rule, so a randomised classifier gets its majority vote."""
    if not defense.stochastic:
        return defense.predict(candidate) != label
    from src.defenses import MAJORITY, TRIALS

    hits = sum(1 for _ in range(TRIALS) if defense.predict(candidate, rng) == label)
    return hits < MAJORITY


def robust_accuracy(defense, inputs, labels, attack, rng=None):
    """Fraction of points the defence still classifies correctly after `attack` has had its turn.

    `attack(x, label, index)` returns the perturbed input. The index is passed so a replayed set of
    precomputed transfer examples can be looked up positionally rather than by value. A point
    already misclassified when clean counts as a failure, which is the usual convention and keeps
    this number comparable to clean accuracy.
    """
    survivors = 0
    for index, (x, label) in enumerate(zip(inputs, labels)):
        candidate = attack(x, label, index)
        if not _misclassified(defense, candidate, label, rng):
            survivors += 1
    return survivors / len(inputs)


def transfer_set(source, inputs, labels, epsilon, steps=30, seed=7):
    """Precompute PGD examples on a source model, to be replayed against every other defence."""
    rng = random.Random(seed)
    return [
        pgd_perturb(source, x, label, epsilon, steps=steps, rng=rng)
        for x, label in zip(inputs, labels)
    ]
